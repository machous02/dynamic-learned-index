from __future__ import annotations

from datetime import datetime
import json
import os
import shutil
from copy import deepcopy
from pathlib import Path
import time
from typing import TYPE_CHECKING, Literal
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.lines import Line2D
import numpy as np
import click
import pandas as pd
import platform
import psutil

from dli.abstract_index import AbstractDynamicIndex
from dli.config.search import SearchConfig
from dli.result import BuildResult, ExperimentSearchResult
from dli.search_strategy import ModelDrivenNormalizedSearchStrategy, ModelDrivenSearchStrategy
from dli.seed import SEED
from experiments.datasets import SUPPORTED_DATASETS, DataDistribution, Dataset, DatasetConfig, DynamicDatasetConfig, QueryDistribution
from loguru import logger
from safetensors.torch import load_model, save_file

from dli.compaction_strategy import SUPPORTED_COMPACTION_STRATEGIES
from dli.compaction_strategy.compaction_strategy import RebuildStrategy
from dli.config.dli import DLIConfig
from dli.config.train_config import SUPPORTED_RETRAIN_STRATEGIES, TrainConfig
from dli.faiss_facade import SUPPORTED_DISTANCE_FUNCTIONS
from dli.learned_index.learned_metric_index import LearnedMetricIndex
from dli.rust_index_facade import RustIndex, map_compaction_strategy, map_distance_fn
from experiments.cli import IndexType, map_index_type_to_class
from experiments.visualization_constants import (
    IMPL_COLORS,
    IMPL_MARKERS,
    IMPL_LABELS,
    INDEX_COLORS,
    INDEX_LABELS,
    DATASET_MARKERS,
    DATASET_LINESTYLES,
    DATASET_NAMES,
    DIAGONAL_LINE_COLOR,
    DIAGONAL_LINE_STYLE,
    DIAGONAL_LINE_WIDTH,
    GRID_COLOR,
    AXIS_LINE_COLOR,
    SCATTER_COLOR,
    SCATTER_EDGE_COLOR,
    SCATTER_EDGE_WIDTH,
    REBUILD_STRATEGY_COLORS,
)

if TYPE_CHECKING:
    from dli.compaction_strategy.bentley_saxe import BentleySaxe

MODELS_PATH = Path('experiments/results/models')
RUST_DUMP = Path('experiments/results/rust_dummy_dump')

DATASET_PREFIX = "/storage/brno12-cerit/home/prochazka/datasets/sisap24"
BASE_DATASET = "10M"
LARGE_DATASET = "100M"
USE_LOCAL = False


EXPERIMENT_DIR = Path(__file__).parent / 'results' / 'final'

SEARCH_START_TIME = None



@click.group()
@click.option('--local-env', type=bool, is_flag=True)
def cli(local_env: bool) -> None:
    """Run different experiments for comparing Python and Rust implementations."""
    if local_env:
        global DATASET_PREFIX
        DATASET_PREFIX = "/Users/plhis/Documents/dip/DynamicLearnedIndex_python/data"
        global BASE_DATASET
        BASE_DATASET = "300K"
        global LARGE_DATASET
        LARGE_DATASET = "300K"
        global USE_LOCAL
        USE_LOCAL = True


def build_index_from_models(index_config: dict, models_path: Path, dump: Path) -> RustIndex:
    train_config = index_config["train_config"]
    train_params = {
        'threshold_samples': index_config["sample_threshold"],
        'batch_size': 256,  # FIXED
        'epochs': train_config.epochs,
        'max_iters': 25,  # FIXED
        'retrain_strategy': "no_retrain",  # FIXED
        'balance': train_config.balance,
        'lr': train_config.lr,
        'early_stopping': train_config.early_stopping,
    }
    level_config_template = {
        'model': {
            'layers': [
                {'type': 'linear', 'value': 128},
                {'type': 'relu'},
            ],  # FIXED
            'train_params': train_params,
            'retrain_params': train_params,
            'weights_path': None,
            'quantize': index_config["quantize"],
            'seed': SEED,
        },
        'bucket_size': index_config["bucket_shape"][0],
    }
    levels = []
    empty_records_path = str(dump / 'bucket-records-empty.bin')
    empty_ids_path = str(dump / 'bucket-ids-empty.bin')
    open(empty_records_path, 'a').close()  # noqa: PTH123
    open(empty_ids_path, 'a').close()  # noqa: PTH123
    for level_idx, model_path in enumerate(sorted(models_path.glob('*.safetensors')), start=1):
        dump_model_path = dump / model_path.name
        shutil.copy(model_path, dump_model_path)
        # dump_model_path.symlink_to(model_path)
        level_config = deepcopy(level_config_template)
        level_config['model']['weights_path'] = str(dump_model_path)
        level = {
            'records_path': empty_records_path,
            'ids_path': empty_ids_path,
            'buckets': [
                {'records_offset': 0, 'ids_offset': 0, 'count': 0} for _ in range(index_config["arity"] ** level_idx)
            ],
            'config': level_config,
        }
        levels.append(level)
    compaction_strategy, rebuild_strategy = map_compaction_strategy(
        index_config["compaction_strategy"], index_config["rebuild_strategy"]
    ).split(':')
    index_meta = {
        'compaction_strategy': {'type': compaction_strategy, 'rebuild_strategy': rebuild_strategy},
        'levels_config': level_config_template,
        'buffer_size': index_config["buffer_size"],
        'input_shape': index_config["bucket_shape"][1],
        'arity': index_config["arity"],
        'distance_fn': map_distance_fn(index_config["distance_function"]),
        'delete_method': 'oid_to_bucket',
        'levels': levels,
        'disk_buffer': {
            'records_path': empty_records_path,
            'ids_path': empty_ids_path,
            'data': {'records_offset': 0, 'ids_offset': 0, 'count': 0},
        },
        "dtype": index_config["dtype"],
    }
    with (dump / 'meta.json').open('w') as f:
        json.dump(index_meta, f)
    index_config = DLIConfig(
        index_class=LearnedMetricIndex,
        arity=index_config['arity'],
        bucket_shape=index_config['bucket_shape'],
        buffer_size=index_config['buffer_size'],
        distance_function=index_config['distance_function'],
        sample_threshold=index_config['sample_threshold'],
        compaction_strategy=index_config['compaction_strategy'],
        rebuild_strategy=index_config['rebuild_strategy'],
        train_config=index_config['train_config'],
        dtype=index_config["dtype"],
        quantize=index_config["quantize"],
        # these are fixed across runs
        search_strategies=['model-driven-normalized'],
        deletion_method='oid_to_bucket',
        bloom_filter_config=None,
    )
    return RustIndex.from_disk(dump, index_config)


###########################
#### FINAL EXPERIMENTS ####
###########################


class ExperimentRunner:
    def __init__(
            self, 
            experiment_dir: Path, 
            index_type: IndexType,
            dataset: Literal["300K", "10M", "100M"], 
            index_config: dict = None, 
            build_index: callable = None,
            run_search: callable = None,
            run_insert: callable = None,
            search_configs: list[SearchConfig] = None,
            append_results: bool = False,
        ) -> None:
        self.experiment_dir = experiment_dir
        self.index_config = index_config or self.default_index_config()
        self.index_type = index_type
        self.dataset = dataset
        self.search_configs = search_configs or self.default_search_configs()
        self.build_index = build_index or self.build_index
        self.run_search = run_search or self.run_search
        self.run_insert = run_insert or self.run_insert
        self.dli = None
        self.append_results = append_results

    def run(self):
        self.experiment_dir.mkdir(parents=True, exist_ok=True)
        self._record_event('experiment_started')
        
        self.save_index_config()
        self.save_search_configs()
        
        dataset = self.build_dataset(self.dataset, self.index_config.get('dtype', self.index_type.dtype))
        self._record_event('dataset_loaded')
        
        self.dli = self.build_index(self.index_type, self.index_config, dataset)
        self._record_event('experiment_initialized')
        
        
        insert_result = self.run_insert(self.dli, dataset, self.experiment_dir)
        self.save_insert_result(insert_result)
        self._record_event('insertion_completed')

        search_results = self.run_search(self.dli, dataset, self.search_configs, self.experiment_dir)
        self.save_search_results(search_results)
        self._record_event('search_completed')

        self.save_machine_info()


    @staticmethod
    def run_insert(dli: AbstractDynamicIndex, dataset: Dataset, experiment_dir: Path) -> BuildResult:
        logger.info('Start: insert')
        insert_result = dli.insert_objects_sequentially(dataset.X, dataset.I)
        logger.info('End: insert')
        return insert_result
        

    @staticmethod
    def run_search(
        dli: AbstractDynamicIndex, dataset: Dataset, search_configs: list[SearchConfig], experiment_dir: Path
    ) -> ExperimentSearchResult:
        search_results = []
        for search_config in search_configs:
            result = dli.search(search_config, dataset.Q, dataset.GT)
            logger.info(result.get_stats())
            logger.info(f'Search throughput: {int(len(dataset.Q) / result.total_search_time)} QPS')
            search_results.append(result)
        # Save relevant plot data
        logger.info(f'Saving search results to CSV: {experiment_dir / "search_results.csv"}')
        return search_results

    @staticmethod
    def build_dataset(dataset: str, dtype: str) -> Dataset:
        dataset_prefix = DATASET_PREFIX
        if not USE_LOCAL:
            if dataset == "DEEP1B_10M":
                dataset_prefix = "/storage/brno12-cerit/home/emma/datasets/dli/DEEP1B"
            if dataset == "VIBE_LLAMA":
                dataset_prefix = "/storage/brno12-cerit/home/emma/datasets/dli/VIBE_LLAMA"
            if dataset == "VIBE_IMAGENET":
                dataset_prefix = "/storage/brno12-cerit/home/emma/datasets/dli/VIBE_IMAGENET"
        dataset = Dataset(
            DynamicDatasetConfig(SUPPORTED_DATASETS[dataset], DataDistribution.UNIFORM, QueryDistribution.DEFAULT), 
            dataset_prefix, 
            dtype,
        )
        dataset._load_dataset()
        return dataset

    @staticmethod
    def default_index_config() -> dict:
        return {
            "arity": 10,
            "bucket_shape": (10_000, 768),
            "buffer_size": 10_000,
            "distance_function": SUPPORTED_DISTANCE_FUNCTIONS["inner-product"],
            "sample_threshold": 80_000,
            "compaction_strategy": SUPPORTED_COMPACTION_STRATEGIES['bentley-saxe'],
            "rebuild_strategy": RebuildStrategy.NO_REBUILD,
            "quantize": False,
            "train_config": TrainConfig(
                retrain_strategy=SUPPORTED_RETRAIN_STRATEGIES["default"](),
                epochs=3,
                lr=0.001,
                balance=False,
                early_stopping=False,
            ),
            "add_to_id": 1,
        }

    @staticmethod
    def default_search_configs() -> list[SearchConfig]:
        return [
            SearchConfig(
                search_strategy=ModelDrivenNormalizedSearchStrategy,
                k=10,
                n_candidates=20_000,
                python_max_workers=1,
                faiss_max_threads=1,
                verbose=True,
                ef_search=None,
            )
        ]

    @staticmethod
    def build_index(
        index_type: IndexType, index_config: dict, dataset: Dataset
    ) -> AbstractDynamicIndex:
        config = DLIConfig(
            index_class=LearnedMetricIndex,
            arity=index_config['arity'],
            bucket_shape=index_config['bucket_shape'],
            buffer_size=index_config['buffer_size'],
            distance_function=index_config['distance_function'],
            sample_threshold=index_config['sample_threshold'],
            compaction_strategy=index_config['compaction_strategy'],
            rebuild_strategy=index_config['rebuild_strategy'],
            train_config=index_config['train_config'],
            dtype=index_config.get("dtype", index_type.dtype),
            add_to_id=dataset.config.dataset_config.index_from_one,
            # these are fixed across runs
            search_strategies=['model-driven-normalized'],
            deletion_method='oid_to_bucket',
            bloom_filter_config=None,
            quantize=index_config["quantize"],
            cold_storage_dir=index_config.get("cold_storage_dir"),
            cold_threshold_level=index_config.get("cold_threshold_level"),
            cold_cache_size=index_config.get("cold_cache_size"),
        )
        index_type = map_index_type_to_class(index_type)
        return index_type(config)

    def save_search_configs(self) -> None:
        with (self.experiment_dir / 'search_configs.json').open('w') as f:
            search_configs = [{
                "k": config.k,
                "n_candidates": config.n_candidates,
            } for config in self.search_configs]
            json.dump(search_configs, f, indent=4)

    def save_index_config(self) -> None:
        with (self.experiment_dir / 'index_config.json').open('w') as f:
            index_config = {
            "arity": self.index_config['arity'],
            "bucket_shape": self.index_config['bucket_shape'],
            "buffer_size": self.index_config['buffer_size'],
            "distance_function": "L2" if self.index_config['distance_function'].distance_function == SUPPORTED_DISTANCE_FUNCTIONS["L2"].distance_function else "inner-product",
            "sample_threshold": self.index_config['sample_threshold'],
            "rebuild_strategy": self.index_config['rebuild_strategy'].value,
            "train_config": {
                "retrain_strategy": self.index_config['train_config'].retrain_strategy.__class__.__name__,
                "epochs": self.index_config['train_config'].epochs,
                "lr": self.index_config['train_config'].lr,
                "balance": self.index_config['train_config'].balance,
                "early_stopping": self.index_config['train_config'].early_stopping,
            },
        }
            json.dump(index_config, f, indent=4)

    def save_search_results(self, results: list[ExperimentSearchResult]) -> None:
        df = pd.DataFrame(
            {
                'n_candidates': [r.n_candidates for r in self.search_configs],
                'avg_recall': [result.avg_recall() for result in results],
                'avg_bucket_selection_time': [result.avg_bucket_selection_time_in_ms() for result in results],
                'avg_search_time': [result.avg_search_time_in_ms() for result in results],
                'avg_time_per_query': [result.avg_time_per_query_in_ms() for result in results],
                'queries_per_second': [result.queries_per_second() for result in results],
                #'build_time': build_result.time,
                'avg_visited_buckets': [result.avg_visited_buckets() for result in results],
                'avg_visited_objects': [result.mean_n_candidates() for result in results],
            },
        )
        if self.append_results and (self.experiment_dir / 'search_results.csv').exists():
            existing_df = pd.read_csv(self.experiment_dir / 'search_results.csv')
            df = pd.concat([existing_df, df], ignore_index=True)
        df.to_csv(self.experiment_dir / 'search_results.csv', index=False)

    def save_insert_result(self, result: BuildResult) -> None:
        if not self.append_results:
            (self.experiment_dir / "build_insert_df.csv").unlink(missing_ok=True)
        result.save_data(self.experiment_dir)

    def _record_event(self, event_name: str) -> None:
        self.record_event(event_name, self.experiment_dir)
    
    @staticmethod
    def record_event(event_name: str, experiment_dir: Path) -> None:
        global SEARCH_START_TIME
        if SEARCH_START_TIME is None:
            SEARCH_START_TIME = time.time()
        
        elapsed = time.time() - SEARCH_START_TIME
        timestamp = datetime.now().strftime('%I:%M:%S %p')
        with open(experiment_dir / 'events.txt', 'a') as f:
            f.write(f'{timestamp}\t{elapsed:.2f}s\t{event_name}\n')
        logger.info(f'Event recorded: {event_name} (elapsed: {elapsed:.2f}s)')

    def save_machine_info(self) -> None:
        machine_info = {
            'platform': platform.platform(),
            'processor': platform.processor(),
            'cpu_count': psutil.cpu_count(logical=False),
            'cpu_count_logical': psutil.cpu_count(logical=True),
            'total_memory_gb': round(psutil.virtual_memory().total / (1024**3), 2),
        }
        with (self.experiment_dir / 'machine_info.json').open('w') as f:
            json.dump(machine_info, f, indent=4)
        logger.info(f'Machine info saved: {machine_info}')

@cli.command()
@click.argument("impl", type=click.Choice(['python', 'rust', 'lmi', 'ivflat', 'rust-bulk']))
@click.argument("arity", type=int)
@click.argument("bucket_size", type=int)
@click.argument("dataset", type=click.Choice(['300K', '10M', '100M', 'DEEP1B_10M', 'VIBE_LLAMA', 'VIBE_IMAGENET']), default="300K")
def final_pareto_frontier(impl: str, arity: int, bucket_size: int, dataset: str) -> None:
    experiment_dir = EXPERIMENT_DIR / 'pareto_frontier' / dataset / f'{impl}_{arity}_{bucket_size}'
    dataset_config: DatasetConfig = SUPPORTED_DATASETS[dataset]
    input_shape = dataset_config.dimensionality
    distance_function = SUPPORTED_DISTANCE_FUNCTIONS[dataset_config.distance_function]
    index_config = ExperimentRunner.default_index_config()
    index_config.update({
        "arity": arity,
        "bucket_shape": (bucket_size, input_shape),
        "buffer_size": bucket_size,
        "distance_function": distance_function,
        "add_to_id": 1 if dataset_config.index_from_one else 0,
        # "dtype": "f32",
    })
    search_cofigs = [
        SearchConfig(
            search_strategy=ModelDrivenNormalizedSearchStrategy,
            k=30,
            n_candidates=ncandidates,
            python_max_workers=1,
            faiss_max_threads=1,
            verbose=True,
            ef_search=None,
        ) for ncandidates in [1000, 2000, 5_000, 10_000, 20_000, 50_000]
    ]
    print(index_config)
    if impl == 'lmi':
        def build_index(index_type: IndexType, index_config: dict, dataset: Dataset) -> AbstractDynamicIndex:
            from experiments.lmi_dynamic_experiment_v1 import LMIDynamicIndexWrapped, LMIConfig
            config = LMIConfig(
                distance_function=index_config['distance_function'],
                bucket_shape=index_config['bucket_shape'],
                search_strategies=['model-driven-normalized'],
                sample_threshold=index_config['sample_threshold'],
                n_training_samples=dataset_config.size,
                n_buckets=dataset_config.size // index_config['bucket_shape'][0],
                train_config=index_config['train_config'],
                add_to_id=1 if dataset_config.index_from_one else 0,
            )
            return LMIDynamicIndexWrapped(config)
        ExperimentRunner(
            experiment_dir, IndexType('python'), dataset, index_config=index_config, search_configs=search_cofigs, build_index=build_index
        ).run()
    elif impl == 'ivflat':
        def build_index(index_type: IndexType, index_config: dict, dataset: Dataset) -> AbstractDynamicIndex:
            from experiments.ivfFlat_dynamic_experiment import IvfFlatDynamicIndexWrapped, IvfFlaConfig
            config = IvfFlaConfig(
                distance_function=index_config['distance_function'],
                bucket_shape=index_config['bucket_shape'],
                search_strategies=['model-driven-normalized'],
                add_to_id=1 if dataset_config.index_from_one else 0,
            )
            return IvfFlatDynamicIndexWrapped(config)
        ExperimentRunner(
            experiment_dir, IndexType('python'), dataset, index_config=index_config, search_configs=search_cofigs, build_index=build_index
        ).run()
    elif impl == 'rust-bulk':
        def run_insert(dli: AbstractDynamicIndex, dataset: Dataset, experiment_dir: Path) -> BuildResult:
            logger.info('Start: insert')
            insert_result = dli.bulk_insert(dataset.X, dataset.I)
            logger.info('End: insert')
            return insert_result
        ExperimentRunner(
            experiment_dir, IndexType('rust'), dataset, index_config=index_config, search_configs=search_cofigs, run_insert=run_insert
        ).run()
    else:
        ExperimentRunner(experiment_dir, IndexType(impl), dataset, index_config=index_config, search_configs=search_cofigs).run()


@cli.command()
def final_recall_variance() -> None:
    params = [
        (3, 1_000), 
        (3, 5_000), 
        (3, 10_000),
        (5, 1_000), 
        (5, 5_000), 
        (5, 10_000),
        (10, 1_000), 
        (10, 5_000), 
        (10, 10_000),
    ]
    for arity, bucket_size in params:
        if MODELS_PATH.exists():
            shutil.rmtree(MODELS_PATH)
        MODELS_PATH.mkdir(exist_ok=True)
        logger.info('Running dump_python_impl_experiment')
        index_config = ExperimentRunner.default_index_config()
        index_config.update({
            "arity": arity,
            "bucket_shape": (bucket_size, 768),
            "buffer_size": bucket_size,
            "dtype": "f32",
        })
        search_config = ExperimentRunner.default_search_configs()[0]
        experiment_dir = EXPERIMENT_DIR / 'recall_variance' / 'python_dump'
        runner = ExperimentRunner(
            experiment_dir, IndexType.PYTHON, "300K", index_config=index_config, search_configs=[search_config], append_results=True
        )
        runner.run()
        for i, level in enumerate(runner.dli.levels):
            model = level.model
            model_path = MODELS_PATH / f'model-{i}.safetensors'
            state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            save_file(state, model_path)
        
        logger.info('Running load_python_impl_experiment')
        experiment_dir = EXPERIMENT_DIR / 'recall_variance' / 'python_load'
        def build_index(index_type: IndexType, index_config: dict, dataset: Dataset) -> AbstractDynamicIndex:
            dli = ExperimentRunner.build_index(index_type, index_config, dataset)
            compaction: BentleySaxe = dli.compaction_strategy
            for model_path in sorted(MODELS_PATH.glob('*.safetensors')):
                compaction.new_empty_level()
                level = dli.levels[-1]
                load_model(level.model, model_path)
                level.initialized = True
            return dli

        runner = ExperimentRunner(experiment_dir, IndexType.PYTHON, "300K", build_index=build_index, index_config=index_config, search_configs=[search_config], append_results=True)
        runner.run()
        

        logger.info('Running load_rust_impl_experiment')
        experiment_dir = EXPERIMENT_DIR / 'recall_variance' / 'rust_load'
        if RUST_DUMP.exists():
            shutil.rmtree(RUST_DUMP)
        RUST_DUMP.mkdir(exist_ok=True, parents=True)
        def build_index(index_type: IndexType, index_config: dict, _) -> AbstractDynamicIndex:
            # index_config["dtype"] = "f32"
            index_config["dtype"] = "f16"
            return build_index_from_models(index_config, MODELS_PATH, RUST_DUMP)
        
        ExperimentRunner(experiment_dir, IndexType.RUST, "300K", build_index=build_index, index_config=index_config, search_configs=[search_config], append_results=True).run()
    df = pd.DataFrame(params, columns=['arity', 'bucket_size'])
    df.to_csv(EXPERIMENT_DIR / 'recall_variance' / 'params.csv', index=False)

@cli.command()
@click.argument("impl", type=click.Choice(['python', 'rust', 'lmi', 'ivflat']))
def final_memory_consumption(impl: str) -> None:
    dataset = "10M"
    dataset_config: DatasetConfig = SUPPORTED_DATASETS[dataset]
    experiment_dir = EXPERIMENT_DIR / 'memory_consumption' / impl
    index_config = ExperimentRunner.default_index_config()
    if impl == 'lmi':
        def build_index(index_type: IndexType, index_config: dict, dataset: Dataset) -> AbstractDynamicIndex:
            from experiments.lmi_dynamic_experiment_v1 import LMIDynamicIndexWrapped, LMIConfig
            config = LMIConfig(
                distance_function=index_config['distance_function'],
                bucket_shape=index_config['bucket_shape'],
                search_strategies=['model-driven-normalized'],
                sample_threshold=index_config['sample_threshold'],
                n_training_samples=dataset_config.size,
                n_buckets=dataset_config.size // index_config['bucket_shape'][0],
                train_config=index_config['train_config'],
                add_to_id=1 if dataset_config.index_from_one else 0,
            )
            return LMIDynamicIndexWrapped(config)
        ExperimentRunner(
            experiment_dir, IndexType('python'), dataset, index_config=index_config, build_index=build_index
        ).run()
    elif impl == 'ivflat':
        def build_index(index_type: IndexType, index_config: dict, dataset: Dataset) -> AbstractDynamicIndex:
            from experiments.ivfFlat_dynamic_experiment import IvfFlatDynamicIndexWrapped, IvfFlaConfig
            config = IvfFlaConfig(
                distance_function=index_config['distance_function'],
                bucket_shape=index_config['bucket_shape'],
                search_strategies=['model-driven-normalized'],
                add_to_id=1 if dataset_config.index_from_one else 0,
            )
            return IvfFlatDynamicIndexWrapped(config)
        ExperimentRunner(
            experiment_dir, IndexType('python'), dataset, index_config=index_config, build_index=build_index
        ).run()
    else:
        ExperimentRunner(experiment_dir, IndexType(impl), dataset, index_config=index_config).run()

@cli.command()
def final_quantization() -> None:
    for dtype, use_quantization in [
        ('f32', True), ('f32', False), ('f16', False), ('f16', True)
    ]:
        impl = f'rust-{dtype}' if use_quantization else 'rust'
        index_config = ExperimentRunner.default_index_config()
        index_config["dtype"] = dtype
        index_config["quantize"] = use_quantization
        experiment_dir = EXPERIMENT_DIR / 'quantization' / f'{impl}_{dtype}_{"quantized" if use_quantization else "normal"}'
        ExperimentRunner(experiment_dir, IndexType.RUST, "10M", index_config=index_config, append_results=True).run()

@cli.command()
def final_cold_storage() -> None:
    for ram in [0]:
        for level in [4]:
            experiment_dir = EXPERIMENT_DIR / 'cold_storage' / f'level_{level}_ram_{ram}GB'
            def build_index(index_type: IndexType, index_config: dict, dataset: Dataset) -> AbstractDynamicIndex:
                cold_storage_dir = os.getenv("SCRATCHDIR")
                if cold_storage_dir is None:
                    raise ValueError("SCRATCHDIR environment variable not set for cold storage experiments")
                index_config["cold_storage_dir"] = Path(cold_storage_dir) / f'level_{level}_ram_{ram}GB'
                index_config["cold_threshold_level"] = level
                index_config["cold_cache_size"] = ram
                return ExperimentRunner.build_index(index_type, index_config, dataset)
            ExperimentRunner(experiment_dir, IndexType.RUST, "300K", build_index=build_index).run()

# Configure matplotlib for publication-quality plots
mpl.rcParams['font.family'] = 'sans-serif'
mpl.rcParams['font.sans-serif'] = ['Arial', 'Helvetica']
mpl.rcParams['font.size'] = 10
mpl.rcParams['axes.labelsize'] = 11
mpl.rcParams['axes.titlesize'] = 12
mpl.rcParams['xtick.labelsize'] = 9
mpl.rcParams['ytick.labelsize'] = 9
mpl.rcParams['legend.fontsize'] = 10
mpl.rcParams['figure.titlesize'] = 13
mpl.rcParams['lines.linewidth'] = 1.5
mpl.rcParams['lines.markersize'] = 6
mpl.rcParams['axes.linewidth'] = 0.8
mpl.rcParams['xtick.major.width'] = 0.8
mpl.rcParams['ytick.major.width'] = 0.8


@cli.command()
@click.option('--experiment-dir', type=str, default=str(EXPERIMENT_DIR), help='Directory containing final experiment results')
@click.option('--dataset', type=str, default="300K", help='')
def final_visualize(experiment_dir: str, dataset: str) -> None:
    """Generate publication-quality visualizations for all final experiments."""
    experiment_dir = Path(experiment_dir)
    # visualize_recall_variance(experiment_dir)
    visualize_batch_performance(experiment_dir)
    # visualize_python_vs_rust_dynamic_batch_performance(experiment_dir)
    # visualize_batch_medium_delete(experiment_dir)
    # visualize_dynamic_bottleneck_timeline(experiment_dir)
    # visualize_build_time_dynamic_python_x_rust(experiment_dir)
    # visualize_build_time_indexes(experiment_dir)
    # visualize_dynamic_delete_strategy_grid(experiment_dir)
    # visualize_dynamic_delete_speedup_ratio_trellis(experiment_dir)
    # visualize_batch_performance_clustered(experiment_dir)
    # visualize_index_comparison(experiment_dir)
    # visualize_index_comparison_llama(experiment_dir)
    # visualize_pareto_frontier(experiment_dir)
    # visualize_build_time(experiment_dir)
    # visualize_memory_consumption(experiment_dir)
    # visualize_memory_consumption_indexes(experiment_dir)
    # visualize_quantization(experiment_dir)
    # visualize_bulk_insert(experiment_dir)
    # visualize_cold_storage(experiment_dir)
    logger.info('All visualizations complete!')


#####################
# I am sorry for the code

def visualize_batch_performance(experiment_dir: Path) -> None:
    """
    Visualize batch performance over time with dual-panel layout.

    Uses the non-clustered batch results only. Clustered results are rendered
    separately by visualize_batch_performance_clustered().
    """
    # Split plots by dataset into one big figure; include clustered datasets (e.g., 10M_clustered)
    _visualize_batch_performance(
        experiment_dir,
        include_clustered=None,
        split_by_dataset=True,
        output_stem='batch_performance_all_datasets',
        stats_stem='batch_performance_statistics',
        plot_title_suffix='Across Datasets',
        stats_header='BATCH PERFORMANCE ANALYSIS - ALL DATASETS',
    )


def visualize_batch_performance_clustered(experiment_dir: Path) -> None:
    """Visualize clustered batch performance: Recall vs Build Time (10M_clustered dataset only)."""
    output_dir = experiment_dir / 'visualization'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    dynamic_root = experiment_dir / 'dynamic'
    if not dynamic_root.exists():
        logger.warning(f'Dynamic results directory not found: {dynamic_root}')
        return
    
    # Load recall and build time data for 10M_clustered dataset
    all_data = {}
    
    for index_dir in sorted(dynamic_root.glob('*/bs_*10_10k*')):
        if not index_dir.is_dir():
            continue
        
        # Only process 10M_clustered directories
        if '10M_clustered' not in index_dir.name:
            continue
        
        parent = index_dir.parent.name  # rust, lmi, ivflat, python
        
        # Skip python implementation
        if parent == 'python':
            continue
        
        # Load search_df.csv for recall
        search_df_file = index_dir / 'search_df.csv'
        if not search_df_file.exists():
            continue
        
        # Load build_insert_df.csv for build time
        build_df_file = index_dir / 'build_insert_df.csv'
        if not build_df_file.exists():
            continue
        
        try:
            search_df = pd.read_csv(search_df_file)
            build_df = pd.read_csv(build_df_file)
            
            # Keep only the last entry for each batch in search_df
            if 'batch' in search_df.columns:
                search_df = search_df.reset_index(drop=True)
                search_df['__row_order'] = np.arange(len(search_df))
                search_df = search_df.sort_values('__row_order').drop_duplicates('batch', keep='last').drop(columns='__row_order')
            else:
                continue
            
            # Ensure batch column exists in both
            if 'batch' not in build_df.columns:
                continue
            
            # Merge on batch number
            merged_df = pd.merge(search_df, build_df, on='batch', how='inner')
            if merged_df.empty:
                continue
            
            batch_data = {}
            for _, row in merged_df.iterrows():
                batch_num = int(row['batch'])
                recall = row['avg_recall'] / 100.0 if pd.notna(row['avg_recall']) else np.nan
                total_time = row['total_time'] if pd.notna(row['total_time']) else np.nan
                n_ops = row['n_object_operations'] if pd.notna(row['n_object_operations']) else np.nan
                
                # Calculate IPS (inserts per second)
                ips = (n_ops / total_time) if (pd.notna(n_ops) and pd.notna(total_time) and total_time > 0) else np.nan
                
                batch_data[batch_num] = {
                    'recall': recall,
                    'ips': ips,
                }
            
            if batch_data:
                if parent not in all_data:
                    all_data[parent] = {}
                # Store 10M_clustered dataset
                all_data[parent]['10M_clustered'] = batch_data
        except Exception as e:
            logger.warning(f'Error loading data from {index_dir}: {e}')
            continue
    
    if not all_data:
        logger.warning('No clustered batch performance data (10M_clustered) found')
        return
    
    # Create single plot: Recall vs Build Time
    fig, ax = plt.subplots(figsize=(14, 8))
    
    index_colors = INDEX_COLORS.copy()
    index_display_names = INDEX_LABELS.copy()
    
    for index_type in sorted(all_data.keys()):
        if '10M_clustered' not in all_data[index_type]:
            continue
        
        batch_data = all_data[index_type]['10M_clustered']
        color = index_colors.get(index_type, '#000000')
        display_name = index_display_names.get(index_type, index_type.upper())
        
        recall_values = []
        build_time_values = []
        
        for bn in sorted(batch_data.keys()):
            recall = batch_data[bn]['recall']
            ips = batch_data[bn]['ips']
            
            if pd.notna(recall) and pd.notna(ips):
                recall_values.append(recall)
                build_time_values.append(ips)
        
        if not recall_values:
            continue
        
        # Scatter plot
        ax.scatter(
            recall_values,
            build_time_values,
            s=150,
            alpha=0.75,
            color=color,
            label=display_name,
            edgecolors='black',
            linewidth=1.5,
        )
        
        # Connect points with line
        sorted_indices = np.argsort(recall_values)
        sorted_recall = np.array(recall_values)[sorted_indices]
        sorted_time = np.array(build_time_values)[sorted_indices]
        ax.plot(sorted_recall, sorted_time, color=color, linewidth=2, alpha=0.6, linestyle='--')
    
    # Configure plot
    ax.set_xlabel('Recall', fontweight='bold', fontsize=13)
    ax.set_ylabel('Inserts Per Second (IPS)', fontweight='bold', fontsize=13)
    ax.set_title('Clustered Batch Performance: Recall vs IPS (10M clustered)',
                fontweight='bold', fontsize=14)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.legend(fontsize=12, framealpha=0.95, loc='best')
    ax.set_xlim(0.0, 1.05)
    
    plt.tight_layout()
    output_path = output_dir / 'batch_performance_clustered_all_datasets.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    logger.info(f'Saved clustered batch performance visualization to {output_path}')
    plt.close()
    
    # Generate statistics
    stats_text = "BATCH PERFORMANCE ANALYSIS - CLUSTERED DATASET (10M_clustered)\n"
    stats_text += "=" * 90 + "\n\n"
    stats_text += "VISUALIZATION:\n"
    stats_text += "  Type: Scatter plot with trend lines\n"
    stats_text += "  X-axis: Recall (0.0-1.0)\n"
    stats_text += "  Y-axis: Inserts Per Second (IPS)\n"
    stats_text += "  Points: Individual batches\n"
    stats_text += "  Lines: Trend connecting batches in order\n\n"
    stats_text += "=" * 90 + "\n\n"
    stats_text += "DETAILED RESULTS:\n"
    stats_text += "-" * 90 + "\n"
    
    for index_type in sorted(all_data.keys()):
        if '10M_clustered' not in all_data[index_type]:
            continue
        
        display_name = index_display_names.get(index_type, index_type.upper())
        batch_data = all_data[index_type]['10M_clustered']
        
        stats_text += f"\n{display_name}:\n"
        
        recall_values = []
        ips_values = []
        
        for bn in sorted(batch_data.keys()):
            recall = batch_data[bn]['recall']
            ips = batch_data[bn]['ips']
            
            if pd.notna(recall) and pd.notna(ips):
                recall_values.append(recall)
                ips_values.append(ips)
        
        if recall_values and ips_values:
            stats_text += f"  Batches: {len(recall_values)}\n"
            stats_text += f"  Recall:    Initial={recall_values[0]:.6f}, Final={recall_values[-1]:.6f}, "
            stats_text += f"Mean={np.nanmean(recall_values):.6f}, Min={np.nanmin(recall_values):.6f}, "
            stats_text += f"Max={np.nanmax(recall_values):.6f}\n"
            stats_text += f"  IPS:       Initial={ips_values[0]:.2f} ops/s, Final={ips_values[-1]:.2f} ops/s, "
            stats_text += f"Mean={np.nanmean(ips_values):.2f} ops/s, Min={np.nanmin(ips_values):.2f} ops/s, "
            stats_text += f"Max={np.nanmax(ips_values):.2f} ops/s\n"
        else:
            stats_text += f"  No valid data\n"
    
    stats_file = output_dir / 'batch_performance_clustered_statistics.txt'
    with open(stats_file, 'w') as f:
        f.write(stats_text)
    logger.info(f'Wrote clustered batch performance statistics to {stats_file}')


def visualize_python_vs_rust_dynamic_batch_performance(experiment_dir: Path) -> None:
    """Compare Python and Rust dynamic performance for bs_10_10k_100M with two batch subplots."""
    output_dir = experiment_dir / 'visualization'
    output_dir.mkdir(parents=True, exist_ok=True)

    dynamic_root = experiment_dir / 'dynamic'
    config_name = 'bs_10_10k_100M'
    implementation_dirs = {
        'python': dynamic_root / 'python' / config_name,
        'rust': dynamic_root / 'rust' / config_name,
    }
    colors = IMPL_COLORS.copy()
    markers = IMPL_MARKERS.copy()
    labels = IMPL_LABELS.copy()

    def load_batch_data(search_df_file: Path) -> dict[int, dict[str, float]]:
        if not search_df_file.exists():
            logger.warning(f'Missing search results: {search_df_file}')
            return {}

        df = pd.read_csv(search_df_file)
        if 'batch' not in df.columns:
            logger.warning(f"'batch' column missing in {search_df_file}")
            return {}

        seen_batches = df['batch'].tolist()
        unique_batches = list(dict.fromkeys(seen_batches))
        duplicate_batch_counts = df['batch'].value_counts()
        duplicate_batches = [int(batch) for batch, count in duplicate_batch_counts.items() if count > 1]

        df = df.reset_index(drop=True)
        df['__row_order'] = np.arange(len(df))
        df = df.sort_values('__row_order').drop_duplicates('batch', keep='last').drop(columns='__row_order')

        batch_data: dict[int, dict[str, float]] = {}
        for _, row in df.iterrows():
            batch_num = int(row['batch'])
            batch_data[batch_num] = {
                'recall': (row['avg_recall'] / 100.0) if pd.notna(row['avg_recall']) else np.nan,
                'qps': row['queries_per_second'] if pd.notna(row['queries_per_second']) else np.nan,
            }
        return batch_data

    all_data = {}
    for impl_name, impl_dir in implementation_dirs.items():
        batch_data = load_batch_data(impl_dir / 'search_df.csv')
        if batch_data:
            all_data[impl_name] = batch_data

    if len(all_data) < 2:
        logger.error('Could not load both Python and Rust dynamic batch results for bs_10_10k_100M')
        return

    common_batches = sorted(set(all_data['python'].keys()) & set(all_data['rust'].keys()))
    if not common_batches:
        logger.error('No common batches found between Python and Rust dynamic results')
        return

    fig, (ax_recall, ax_qps) = plt.subplots(1, 2, figsize=(16, 6))

    # Recall subplot: scatter Python vs Rust (not over batches, but comparing implementations)
    python_data_obj = all_data['python']
    rust_data_obj = all_data['rust']
    batch_numbers_py = [batch for batch in common_batches if batch in python_data_obj]
    python_recall_values = [python_data_obj[batch]['recall'] for batch in batch_numbers_py]
    rust_recall_values = [rust_data_obj[batch]['recall'] for batch in batch_numbers_py]
    
    # Scatter plot: each batch is a point
    ax_recall.scatter(
        python_recall_values,
        rust_recall_values,
        s=120,
        alpha=0.7,
        color=SCATTER_COLOR,
        edgecolors=SCATTER_EDGE_COLOR,
        linewidth=SCATTER_EDGE_WIDTH,
        label='Batches',
    )
    
    # Add diagonal line (perfect agreement) spanning full axis range
    ax_recall.plot([0, 1], [0, 1], DIAGONAL_LINE_COLOR + DIAGONAL_LINE_STYLE, alpha=0.3, linewidth=DIAGONAL_LINE_WIDTH, label='Perfect agreement')
    
    ax_recall.set_title('Python vs Rust Recall', fontweight='bold', fontsize=13)
    ax_recall.set_xlabel('Python Recall', fontweight='bold', fontsize=12)
    ax_recall.set_ylabel('Rust Recall', fontweight='bold', fontsize=12)
    min_val = min(min(python_recall_values), min(rust_recall_values))
    max_val = max(max(python_recall_values), max(rust_recall_values))
    ax_recall.set_xlim(min_val - 0.02, max_val + 0.02)
    ax_recall.set_ylim(min_val - 0.02, max_val + 0.02)
    ax_recall.grid(True, alpha=0.3, linestyle=DIAGONAL_LINE_STYLE)
    ax_recall.legend(fontsize=10, framealpha=0.95, loc='best')
    ax_recall.set_aspect('equal')

    # QPS subplot: batch progression for both implementations
    for impl_name in ['python', 'rust']:
        batch_data = all_data[impl_name]
        batch_numbers = [batch for batch in common_batches if batch in batch_data]
        qps_values = [batch_data[batch]['qps'] for batch in batch_numbers]

        color = colors[impl_name]
        marker = markers[impl_name]
        label = labels[impl_name]

        ax_qps.plot(
            batch_numbers,
            qps_values,
            marker=marker,
            markersize=7,
            linewidth=2.2,
            color=color,
            label=label,
            markeredgecolor='black',
            markeredgewidth=0.8,
        )

    ax_qps.set_title('QPS vs Batch', fontweight='bold', fontsize=13)
    ax_qps.set_xlabel('Batch Number', fontweight='bold', fontsize=12)
    ax_qps.set_ylabel('Queries Per Second (QPS)', fontweight='bold', fontsize=12)
    ax_qps.set_yscale('log')
    ax_qps.grid(True, alpha=0.3, linestyle='--', which='both')
    ax_qps.legend(fontsize=10, framealpha=0.95, loc='best')
    ax_qps.set_xticks(common_batches)
    ax_qps.set_xlim(min(common_batches) - 0.5, max(common_batches) + 0.5)

    plt.tight_layout()
    output_path = output_dir / 'python_vs_rust_dynamic_bs_10_10k_100M.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    logger.info(f'✓ Saved visualization: {output_path}')
    plt.close()

    stats_text = 'PYTHON VS RUST DYNAMIC BATCH COMPARISON\n'
    stats_text += '=' * 90 + '\n\n'
    stats_text += f'CONFIGURATION: {config_name}\n'
    stats_text += f'BATCHES: {common_batches}\n\n'

    for impl_name in ['python', 'rust']:
        batch_data = all_data[impl_name]
        batch_numbers = [batch for batch in common_batches if batch in batch_data]
        recall_values = [batch_data[batch]['recall'] for batch in batch_numbers]
        qps_values = [batch_data[batch]['qps'] for batch in batch_numbers]

        stats_text += f'{impl_name.upper()}\n'
        stats_text += f'  Recall: Initial={recall_values[0]:.6f}, Final={recall_values[-1]:.6f}, Mean={np.nanmean(recall_values):.6f}\n'
        stats_text += f'  QPS:    Initial={qps_values[0]:.2f}, Final={qps_values[-1]:.2f}, Mean={np.nanmean(qps_values):.2f}\n\n'

    stats_file = output_dir / 'python_vs_rust_dynamic_bs_10_10k_100M_statistics.txt'
    with open(stats_file, 'w') as f:
        f.write(stats_text)


def visualize_dynamic_bottleneck_timeline(experiment_dir: Path) -> None:
    """Create Dynamic Bottleneck Timeline bubble plots for two experiment groups:
    - constant_random (bs_10_10k_10M_constant_random*)
    - medium_insert_random_delete (bs_10_10k_10M_medium_insert_random_delete*)

    Each data point is a bubble: x=batch (1..N), y=QPS (log scale), size=build/update time,
    color intensity = recall (darker == higher recall). Excludes any dirs with "python" in name.
    """
    output_dir = experiment_dir / 'visualization'
    output_dir.mkdir(parents=True, exist_ok=True)

    dynamic_root = experiment_dir / 'dynamic-delete'
    if not dynamic_root.exists():
        logger.warning(f'Dynamic delete directory not found: {dynamic_root}')
        return

    groups = {
        'constant_random': 'bs_10_10k_10M_constant_random',
        'medium_insert_random_delete': 'bs_10_10k_10M_medium_insert_random_delete',
    }

    # Create a combined figure with 2 rows (groups) and 2 columns (left: Recall vs QPS, right: Batch vs IPS)
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    # Flattening convenience (axes[row, col])
    marker_cycle = ['o', 's', '^', 'D', 'v', 'P', 'X']

    any_plots = False
    for row_idx, (group_key, prefix) in enumerate(groups.items()):
        # collect config directories for this group, exclude python implementations
        configs = [p for p in sorted(dynamic_root.glob(f'{prefix}*')) if p.is_dir() and 'python' not in p.name.lower()]
        if not configs:
            logger.warning(f'No configs found for group {group_key} under {dynamic_root}')
            continue

        any_plots = True
        # gather per-implementation, per-batch data
        impl_data: dict[str, dict[int, dict[str, float]]] = {}
        for cfg in configs:
            name = cfg.name
            # try to infer implementation key from known labels
            impl_type = None
            for key in INDEX_LABELS.keys():
                if key.lower() in name.lower():
                    impl_type = key
                    break
            if impl_type is None:
                # fallback: take suffix after last underscore
                impl_type = name.split('_')[-1]

            search_csv = cfg / 'search_df.csv'
            if not search_csv.exists():
                logger.warning(f'Missing search_df.csv for {cfg}')
                continue

            try:
                sdf = pd.read_csv(search_csv)
            except Exception as e:
                logger.warning(f'Error reading {search_csv}: {e}')
                continue

            # Determine columns
            batch_col = 'batch' if 'batch' in sdf.columns else sdf.columns[0]
            qps_col = next((c for c in ['queries_per_second', 'qps', 'queries/s', 'queries_per_sec'] if c in sdf.columns), None)
            recall_col = next((c for c in ['avg_recall', 'recall', 'mean_recall'] if c in sdf.columns), None)

            points: dict[int, dict[str, float]] = {}
            for _, row in sdf.iterrows():
                try:
                    b = int(row[batch_col])
                except Exception:
                    continue
                qps = float(row[qps_col]) if (qps_col and pd.notna(row[qps_col])) else np.nan
                raw_recall = float(row[recall_col]) if (recall_col and pd.notna(row[recall_col])) else np.nan
                recall = (raw_recall / 100.0) if raw_recall > 1.0 else raw_recall
                points[b] = {'qps': qps, 'recall': recall}

            # load build/update times (prefer build_insert_df.csv, fallback to build_delete_df.csv)
            build_csv = cfg / 'build_insert_df.csv'
            if not build_csv.exists():
                build_csv = cfg / 'build_delete_df.csv'

            build_times: dict[int, float] = {}
            ips_map: dict[int, float] = {}
            if build_csv.exists():
                try:
                    bdf = pd.read_csv(build_csv)
                    # find plausible time column
                    time_col = next((c for c in bdf.columns if any(k in c.lower() for k in ('build', 'insert', 'time', 'duration', 'elapsed')) and c != 'batch'), None)
                    # find inserts-per-second column if present
                    ips_col = next((c for c in bdf.columns if any(k in c.lower() for k in ('inserts_per_second', 'inserts_per_sec', 'inserts/s', 'ips', 'throughput')) and c != 'batch'), None)
                    if time_col is None:
                        numeric_cols = [c for c in bdf.columns if c != 'batch' and pd.api.types.is_numeric_dtype(bdf[c])]
                        time_col = numeric_cols[0] if numeric_cols else None
                    if time_col:
                        for _, r in bdf.iterrows():
                            try:
                                bi = int(r['batch'])
                            except Exception:
                                continue
                            build_times[bi] = float(r[time_col]) if pd.notna(r[time_col]) else np.nan
                            # Prefer computing IPS from n_object_operations / total_time when available
                            if 'n_object_operations' in bdf.columns and 'total_time' in bdf.columns:
                                nops = r.get('n_object_operations')
                                ttot = r.get('total_time')
                                try:
                                    if pd.notna(nops) and pd.notna(ttot) and float(ttot) > 0:
                                        ips_map[bi] = float(nops) / float(ttot)
                                    else:
                                        ips_map[bi] = np.nan
                                except Exception:
                                    ips_map[bi] = np.nan
                            elif ips_col and pd.notna(r.get(ips_col)):
                                try:
                                    ips_map[bi] = float(r[ips_col])
                                except Exception:
                                    ips_map[bi] = np.nan
                except Exception as e:
                    logger.warning(f'Error reading {build_csv}: {e}')

            # merge
            for b, meta in points.items():
                meta['build_time'] = build_times.get(b, np.nan)
                meta['ips'] = ips_map.get(b, np.nan)

            impl_data[impl_type] = points

        # Plot up to 3 implementations for clarity
        impls = sorted(impl_data.keys())[:3]
        if not impls:
            logger.warning(f'No implementations to plot for group {group_key}')
            continue

        # find global max build time for size scaling
        max_build = 0.0
        for impl in impls:
            for b, m in impl_data[impl].items():
                bt = m.get('build_time', np.nan)
                if pd.notna(bt) and bt > max_build:
                    max_build = bt
        if max_build <= 0:
            max_build = 1.0

        ax_left = axes[row_idx, 0]
        ax_right = axes[row_idx, 1]

        for i, impl in enumerate(impls):
            pts = impl_data[impl]
            # use batch order for chronological connections but plot x as recall
            batch_order = sorted(pts.keys())
            recalls_seq = [pts[b].get('recall', np.nan) for b in batch_order]
            qps_seq = [pts[b].get('qps', np.nan) for b in batch_order]
            build_times_seq = [pts[b].get('build_time', np.nan) for b in batch_order]

            base_color = INDEX_COLORS.get(impl, '#333333')
            label = INDEX_LABELS.get(impl, impl)

            # prepare chronological line (connect only valid recall+qps points in batch order) on left axis
            line_x = []
            line_y = []
            for r, q in zip(recalls_seq, qps_seq):
                if pd.notna(r) and pd.notna(q):
                    line_x.append(float(r))
                    line_y.append(float(q))
            if line_x and line_y:
                ax_left.plot(line_x, line_y, color=base_color, linewidth=0.9, alpha=0.8, zorder=1)

            # scatter: only include points with valid recall and qps
            x_sc = []
            y_sc = []
            recalls_sc = []
            builds_sc = []
            for r, q, bt in zip(recalls_seq, qps_seq, build_times_seq):
                if pd.notna(r) and pd.notna(q):
                    x_sc.append(float(r))
                    y_sc.append(float(q))
                    recalls_sc.append(float(r))
                    builds_sc.append(bt)

            # color bubbles using the index base color; vary alpha by recall (darker==higher recall)
            colors_map = []
            for r in recalls_sc:
                rr = float(min(max(0.0, r), 1.0))
                alpha = 0.30 + 0.70 * rr
                colors_map.append(mpl.colors.to_rgba(base_color, alpha=alpha))

            if x_sc and y_sc:
                ax_left.scatter(
                    x_sc,
                    y_sc,
                    s=140,
                    c=colors_map,
                    edgecolors='black',
                    linewidths=0.6,
                    marker='o',
                    label=label,
                    alpha=1.0,
                    zorder=3,
                )

            # Right subplot: Batch vs IPS (use ips if available, else fallback to 1/build_time)
            batch_nums = batch_order
            ips_seq = [pts[b].get('ips', np.nan) for b in batch_nums]
            # fallback compute
            if all(pd.isna(v) for v in ips_seq):
                ips_seq = [ (1.0 / bt) if (pd.notna(bt) and bt > 0) else np.nan for bt in build_times_seq ]

            # chronological line on right (batch order)
            line_x2 = []
            line_y2 = []
            for b, ipsv in zip(batch_nums, ips_seq):
                if pd.notna(ipsv):
                    line_x2.append(int(b))
                    line_y2.append(float(ipsv))
            if line_x2 and line_y2:
                ax_right.plot(line_x2, line_y2, color=base_color, linewidth=0.9, alpha=0.8, zorder=1)

            # scatter on right (color by recall alpha)
            x_batch_sc = []
            y_ips_sc = []
            colors_right = []
            for b, bt, r, ipsv in zip(batch_nums, build_times_seq, recalls_seq, ips_seq):
                if pd.notna(ipsv):
                    x_batch_sc.append(int(b))
                    y_ips_sc.append(float(ipsv))
                    rr = float(min(max(0.0, r if not pd.isna(r) else 0.0), 1.0))
                    alpha = 0.30 + 0.70 * rr
                    colors_right.append(mpl.colors.to_rgba(base_color, alpha=alpha))

            if x_batch_sc and y_ips_sc:
                ax_right.scatter(
                    x_batch_sc,
                    y_ips_sc,
                    s=140,
                    c=colors_right,
                    edgecolors='black',
                    linewidths=0.6,
                    marker='o',
                    label=None,
                    alpha=1.0,
                    zorder=3,
                )

        # Left axis formatting per row
        ax_left.set_yscale('log')
        ax_left.set_xlabel('Recall', fontweight='bold', fontsize=11)
        ax_left.set_ylabel('Queries Per Second (QPS)', fontweight='bold', fontsize=11)
        ax_left.set_title(f'Dynamic Bottleneck Timeline — {group_key.replace("_", " ")}', fontweight='bold', fontsize=13)
        ax_left.grid(True, alpha=0.25, linestyle='--', which='both')
        ax_left.legend(fontsize=9, framealpha=0.95, loc='best', markerscale=0.6)
        # x ticks: recall range 0..1
        ax_left.set_xlim(0.0, 1.0)
        ax_left.set_xticks(list(np.linspace(0.0, 1.0, 6)))

        # Right axis formatting per row
        ax_right.set_yscale('log')
        ax_right.set_xlabel('Batch Number', fontweight='bold', fontsize=11)
        ax_right.set_ylabel('Inserts Per Second (IPS)', fontweight='bold', fontsize=11)
        ax_right.set_title('Batch Throughput (IPS)', fontweight='bold', fontsize=12)
        ax_right.grid(True, alpha=0.25, linestyle='--', which='both')

    if not any_plots:
        logger.warning('No Dynamic Bottleneck Timeline plots were produced (no groups found)')
        return

    plt.tight_layout()
    out_path = output_dir / 'dynamic_bottleneck_timeline_combined.png'
    plt.savefig(out_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()
    logger.info(f'Saved combined Dynamic Bottleneck Timeline: {out_path}')

    # Generate statistics file
    stats_text = 'DYNAMIC BOTTLENECK TIMELINE ANALYSIS\n'
    stats_text += '=' * 100 + '\n\n'
    
    for row_idx, (group_key, prefix) in enumerate(groups.items()):
        configs = [p for p in sorted(dynamic_root.glob(f'{prefix}*')) if p.is_dir() and 'python' not in p.name.lower()]
        if not configs:
            continue

        stats_text += f'\nGROUP: {group_key.replace("_", " ").upper()}\n'
        stats_text += '-' * 100 + '\n\n'

        impl_data: dict[str, dict[int, dict[str, float]]] = {}
        for cfg in configs:
            name = cfg.name
            impl_type = None
            for key in INDEX_LABELS.keys():
                if key.lower() in name.lower():
                    impl_type = key
                    break
            if impl_type is None:
                impl_type = name.split('_')[-1]

            search_csv = cfg / 'search_df.csv'
            if not search_csv.exists():
                continue

            try:
                sdf = pd.read_csv(search_csv)
            except Exception:
                continue

            batch_col = 'batch' if 'batch' in sdf.columns else sdf.columns[0]
            qps_col = next((c for c in ['queries_per_second', 'qps', 'queries/s', 'queries_per_sec'] if c in sdf.columns), None)
            recall_col = next((c for c in ['avg_recall', 'recall', 'mean_recall'] if c in sdf.columns), None)

            points: dict[int, dict[str, float]] = {}
            for _, row in sdf.iterrows():
                try:
                    b = int(row[batch_col])
                except Exception:
                    continue
                qps = float(row[qps_col]) if (qps_col and pd.notna(row[qps_col])) else np.nan
                raw_recall = float(row[recall_col]) if (recall_col and pd.notna(row[recall_col])) else np.nan
                recall = (raw_recall / 100.0) if raw_recall > 1.0 else raw_recall
                points[b] = {'qps': qps, 'recall': recall}

            build_csv = cfg / 'build_insert_df.csv'
            if not build_csv.exists():
                build_csv = cfg / 'build_delete_df.csv'

            build_times: dict[int, float] = {}
            ips_map: dict[int, float] = {}
            if build_csv.exists():
                try:
                    bdf = pd.read_csv(build_csv)
                    time_col = next((c for c in bdf.columns if any(k in c.lower() for k in ('build', 'insert', 'time', 'duration', 'elapsed')) and c != 'batch'), None)
                    ips_col = next((c for c in bdf.columns if any(k in c.lower() for k in ('inserts_per_second', 'inserts_per_sec', 'inserts/s', 'ips', 'throughput')) and c != 'batch'), None)
                    if time_col is None:
                        numeric_cols = [c for c in bdf.columns if c != 'batch' and pd.api.types.is_numeric_dtype(bdf[c])]
                        time_col = numeric_cols[0] if numeric_cols else None
                    if time_col:
                        for _, r in bdf.iterrows():
                            try:
                                bi = int(r['batch'])
                            except Exception:
                                continue
                            build_times[bi] = float(r[time_col]) if pd.notna(r[time_col]) else np.nan
                            if 'n_object_operations' in bdf.columns and 'total_time' in bdf.columns:
                                nops = r.get('n_object_operations')
                                ttot = r.get('total_time')
                                try:
                                    if pd.notna(nops) and pd.notna(ttot) and float(ttot) > 0:
                                        ips_map[bi] = float(nops) / float(ttot)
                                    else:
                                        ips_map[bi] = np.nan
                                except Exception:
                                    ips_map[bi] = np.nan
                            elif ips_col and pd.notna(r.get(ips_col)):
                                try:
                                    ips_map[bi] = float(r[ips_col])
                                except Exception:
                                    ips_map[bi] = np.nan
                except Exception:
                    pass

            for b, meta in points.items():
                meta['build_time'] = build_times.get(b, np.nan)
                meta['ips'] = ips_map.get(b, np.nan)

            impl_data[impl_type] = points

        impls = sorted(impl_data.keys())[:3]
        for impl in impls:
            pts = impl_data[impl]
            batch_order = sorted(pts.keys())
            recalls = [pts[b].get('recall', np.nan) for b in batch_order]
            qps_vals = [pts[b].get('qps', np.nan) for b in batch_order]
            ips_vals = [pts[b].get('ips', np.nan) for b in batch_order]

            # Filter out NaN values for statistics
            recalls_valid = [r for r in recalls if pd.notna(r)]
            qps_valid = [q for q in qps_vals if pd.notna(q)]
            ips_valid = [ip for ip in ips_vals if pd.notna(ip)]

            label = INDEX_LABELS.get(impl, impl)
            stats_text += f'{label}:\n'
            stats_text += f'  Batches: {len(batch_order)}\n'
            if recalls_valid:
                stats_text += f'  Recall:  min={min(recalls_valid):.6f}, max={max(recalls_valid):.6f}, mean={np.nanmean(recalls_valid):.6f}\n'
            if qps_valid:
                stats_text += f'  QPS:     min={min(qps_valid):.2f}, max={max(qps_valid):.2f}, mean={np.nanmean(qps_valid):.2f}\n'
            if ips_valid:
                stats_text += f'  IPS:     min={min(ips_valid):.2f}, max={max(ips_valid):.2f}, mean={np.nanmean(ips_valid):.2f}\n'
            stats_text += '\n'

    stats_file = output_dir / 'dynamic_bottleneck_timeline_combined_statistics.txt'
    with open(stats_file, 'w') as f:
        f.write(stats_text)
    logger.info(f'Saved statistics to {stats_file}')


def visualize_batch_medium_delete(experiment_dir: Path) -> None:
    """Visualize 'medium' dynamic-delete experiments.

    Scans `dynamic-delete` for config directories that contain 'medium' in
        their name. Produces a 2x1 figure:
            - top: x=Recall (linear), y=QPS (log)
            - bottom: x=Batch, y=DPS (log)
    """
    output_dir = experiment_dir / 'visualization'
    output_dir.mkdir(parents=True, exist_ok=True)

    dynamic_root = experiment_dir / 'dynamic-delete'
    if not dynamic_root.exists():
        logger.warning(f'Dynamic delete directory not found: {dynamic_root}')
        return

    index_colors = INDEX_COLORS
    index_display_names = INDEX_LABELS

    # Collect data: {index_type: {dataset_name: {batch: {qps, recall, dps}}}}
    all_data: dict[str, dict[str, dict[int, dict[str, float]]]] = {}

    # Walk files under dynamic-delete and pick configs that contain 'medium'
    for cfg in sorted(dynamic_root.rglob('*')):
        if not cfg.is_dir():
            continue
        if 'medium' not in cfg.name.lower():
            continue

        # Try to find a search_df.csv (trajectory) inside this directory
        search_csv = cfg / 'search_df.csv'
        if not search_csv.exists():
            continue

        # infer impl base and rebuild strategy from folder name
        parts = cfg.name.split('_')
        # strategy is typically a suffix containing 'Rebuild' (e.g., noRebuild)
        strategy_raw = next((p for p in reversed(parts) if 'rebuild' in p.lower()), 'default')
        impl_base = None
        for key in INDEX_LABELS.keys():
            if key.lower() in cfg.name.lower():
                impl_base = key
                break
        if impl_base is None:
            # fallback: try last meaningful token
            impl_base = parts[-1] if parts else 'unknown'

        # Normalize strategy to canonical keys for DLI if available
        strategy = strategy_raw
        if impl_base == 'rust' and 'REBUILD_STRATEGY_COLORS' in globals():
            for k in REBUILD_STRATEGY_COLORS.keys():
                if k.lower() == strategy_raw.lower():
                    strategy = k
                    break

        impl_key = f"{impl_base}__{strategy}"

        # infer dataset from config name (bs_10_10k_10M...). Remove trailing strategy if present.
        dataset_parts = parts[3:] if len(parts) > 3 else []
        if dataset_parts and dataset_parts[-1].lower() == strategy.lower():
            dataset_parts = dataset_parts[:-1]
        dataset_name = '_'.join(dataset_parts) if dataset_parts else 'unknown'

        try:
            sdf = pd.read_csv(search_csv)
        except Exception as e:
            logger.warning(f'Error reading {search_csv}: {e}')
            continue

        # deduplicate by batch, take last row per batch
        if 'batch' in sdf.columns:
            seen_batches = sdf['batch'].tolist()
            unique_batches = list(dict.fromkeys(seen_batches))
            logger.info(f'Config {cfg.name}: found batches={unique_batches}; keeping last row per batch')
            sdf = sdf.reset_index(drop=True)
            sdf['__row_order'] = np.arange(len(sdf))
            sdf = sdf.sort_values('__row_order').drop_duplicates('batch', keep='last').drop(columns='__row_order')
        else:
            continue

        # detect columns
        qps_col = next((c for c in ['queries_per_second', 'qps', 'queries/s', 'queries_per_sec'] if c in sdf.columns), None)
        recall_col = next((c for c in ['avg_recall', 'recall', 'mean_recall'] if c in sdf.columns), None)

        points: dict[int, dict[str, float]] = {}
        for _, row in sdf.iterrows():
            try:
                b = int(row['batch'])
            except Exception:
                continue
            qps = float(row[qps_col]) if (qps_col and pd.notna(row[qps_col])) else np.nan
            raw_recall = float(row[recall_col]) if (recall_col and pd.notna(row[recall_col])) else np.nan
            recall = (raw_recall / 100.0) if raw_recall > 1.0 else raw_recall
            points[b] = {'qps': qps, 'recall': recall}

        # load delete/build csv for DPS
        delete_csv = cfg / 'build_delete_df.csv'
        dps_map: dict[int, float] = {}
        if delete_csv.exists():
            try:
                ddf = pd.read_csv(delete_csv)
                logger.info(f'Config {cfg.name} (delete): columns={list(ddf.columns)}')
                # If delete CSV contains multiple rows per batch, keep the last one
                if 'batch' in ddf.columns:
                    seen_del_batches = ddf['batch'].tolist()
                    unique_del_batches = list(dict.fromkeys(seen_del_batches))
                    logger.info(f'Config {cfg.name} (delete): found batches={unique_del_batches}; keeping last row per batch')
                    
                    # Extract n_object_operations from first non-zero row BEFORE deduplicating
                    config_n_ops = np.nan
                    if 'n_object_operations' in ddf.columns:
                        non_zero = ddf[ddf['n_object_operations'] != 0.0]['n_object_operations']
                        if len(non_zero) > 0:
                            config_n_ops = non_zero.iloc[0]
                            logger.info(f'Config {cfg.name}: extracted n_object_operations={config_n_ops} from non-zero row')
                    
                    # Now deduplicate
                    ddf = ddf.reset_index(drop=True)
                    ddf['__row_order'] = np.arange(len(ddf))
                    ddf = ddf.sort_values('__row_order').drop_duplicates('batch', keep='last').drop(columns='__row_order')

                # detect dps column
                dps_col = next((c for c in ddf.columns if any(k in c.lower() for k in ('deletions_per_second', 'deletes_per_second', 'deletions/s', 'dps', 'throughput')) and c != 'batch'), None)
                for _, r in ddf.iterrows():
                    try:
                        bi = int(r['batch'])
                    except Exception:
                        continue
                    val = np.nan
                    # use extracted n_object_operations / total_time
                    if pd.notna(config_n_ops) and 'total_time' in ddf.columns:
                        try:
                            ttot = r.get('total_time')
                            if pd.notna(ttot) and float(ttot) > 0:
                                val = float(config_n_ops) / float(ttot)
                        except Exception as ex:
                            logger.warning(f'Error computing DPS for batch {bi}: {ex}')
                            val = np.nan
                    if pd.isna(val) and dps_col and pd.notna(r.get(dps_col)):
                        try:
                            val = float(r.get(dps_col))
                        except Exception:
                            val = np.nan
                    dps_map[bi] = val
                logger.info(f'Config {cfg.name} (delete): dps_map={dps_map}')
            except Exception as e:
                logger.warning(f'Error reading {delete_csv}: {e}')

        # merge
        for b, meta in points.items():
            meta['dps'] = dps_map.get(b, np.nan)

        if impl_key not in all_data:
            all_data[impl_key] = {}
        all_data[impl_key][dataset_name] = points

    if not all_data:
        logger.warning('No medium-delete data found')
        return

    # Plot with 2 subplots stacked vertically: Recall vs QPS | Batch vs DPS
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 12))

    # Keep track of which impls we've labeled to avoid duplicate legend entries.
    # Also prepare strategy-based colors for implementations (shades around base color).
    labeled = set()
    # collect strategies per base impl
    base_to_strategies: dict[str, set[str]] = {}
    for key in all_data.keys():
        if '__' in key:
            base, strat = key.split('__', 1)
        else:
            base, strat = key, 'default'
        base_to_strategies.setdefault(base, set()).add(strat)

    # create strategy color maps per base impl
    strategy_color_map: dict[str, dict[str, str]] = {}
    for base, strategies in base_to_strategies.items():
        base_color = INDEX_COLORS.get(base, '#000000')
        strat_list = sorted(list(strategies))
        cmap = {}
        # For Dynamic Learned Index (key 'rust'), prefer explicit strategy colors
        if base == 'rust' and 'REBUILD_STRATEGY_COLORS' in globals():
            for strat in strat_list:
                cmap[strat] = REBUILD_STRATEGY_COLORS.get(strat, base_color)
        else:
            # create simple shade factors (1.0, 0.85, 0.7, ...) for other bases
            factors = [1.0 - 0.15 * i for i in range(len(strat_list))]
            for strat, fac in zip(strat_list, factors):
                rgb = np.array(mpl.colors.to_rgb(base_color))
                shaded = np.clip(rgb * fac, 0, 1)
                cmap[strat] = mpl.colors.to_hex(shaded)
        strategy_color_map[base] = cmap

    for index_type in sorted(all_data.keys()):
        if '__' in index_type:
            base, strat = index_type.split('__', 1)
        else:
            base, strat = index_type, 'default'
        color = strategy_color_map.get(base, {}).get(strat, index_colors.get(base, '#000000'))
        display_base = index_display_names.get(base, base)
        display_name = f"{display_base} ({strat})" if strat and strat != 'default' else display_base

        for dataset_name, batch_map in all_data[index_type].items():
            batches = sorted(batch_map.keys())
            if not batches:
                continue
            recall_vals = [batch_map[b]['recall'] for b in batches]
            qps_vals = [batch_map[b]['qps'] for b in batches]
            dps_vals = [batch_map[b].get('dps', np.nan) for b in batches]
            # label per full impl+strategy so rebuild strategies show separately
            label = display_name if index_type not in labeled else None
            ax1.plot(recall_vals, qps_vals, marker='o', markersize=6, linewidth=1.8, label=label, color=color, alpha=0.95)
            ax2.plot(batches, dps_vals, marker='o', markersize=6, linewidth=1.8, label=label, color=color, alpha=0.95)

            # Mark start/end points to match the batch performance trajectory style.
            valid_left = [(r, q) for r, q in zip(recall_vals, qps_vals) if pd.notna(r) and pd.notna(q)]
            if valid_left:
                start_r, start_q = valid_left[0]
                end_r, end_q = valid_left[-1]
                ax1.scatter(start_r, start_q, s=140, marker='D', facecolors='white', edgecolors=color, linewidths=1.6, zorder=5)
                ax1.scatter(end_r, end_q, s=210, marker='*', facecolors=color, edgecolors='black', linewidths=1.0, zorder=6)
                ax1.annotate('start', xy=(start_r, start_q), xytext=(6, 6), textcoords='offset points', fontsize=8, fontweight='bold', color=color, ha='left', va='bottom', zorder=7)
                ax1.annotate('end', xy=(end_r, end_q), xytext=(6, -8), textcoords='offset points', fontsize=8, fontweight='bold', color=color, ha='left', va='top', zorder=7)
            labeled.add(index_type)

    # Collect rust points so we can build a zoomed plot for rebuild strategies.
    rust_recall_all = []
    rust_qps_all = []
    for index_type in all_data.keys():
        if '__' in index_type:
            base, strat = index_type.split('__', 1)
        else:
            continue
        if base != 'rust':
            continue
        for dataset_name, batch_map in all_data[index_type].items():
            for b in sorted(batch_map.keys()):
                r = batch_map[b]['recall']
                q = batch_map[b]['qps']
                if pd.notna(r) and pd.notna(q):
                    rust_recall_all.append(r)
                    rust_qps_all.append(q)
    
    if rust_recall_all:
        # Will create new figure below after closing main fig
        # Calculate zoom bounds (with 15% padding)
        recall_min, recall_max = min(rust_recall_all), max(rust_recall_all)
        qps_min, qps_max = min(rust_qps_all), max(rust_qps_all)
        recall_pad = (recall_max - recall_min) * 0.15 if recall_max > recall_min else 0.05
        qps_pad = (qps_max - qps_min) * 0.15 if qps_max > qps_min else 0.05
        zoom_recall_min = max(0, recall_min - recall_pad)
        zoom_recall_max = min(1, recall_max + recall_pad)
        zoom_qps_min = qps_min / 1.3 if qps_min > 0 else qps_min
        zoom_qps_max = qps_max * 1.3
    else:
        pass  # No rust data to zoom

    ax1.set_xlabel('Recall', fontweight='bold', fontsize=12)
    ax1.set_ylabel('Search Throughput (QPS)', fontweight='bold', fontsize=12)
    ax1.set_yscale('log')
    ax1.grid(True, alpha=0.3, linestyle='--', which='both')
    ax1.set_title('Recall vs QPS Comparison', fontweight='bold', fontsize=12)

    ax2.set_xlabel('Batch', fontweight='bold', fontsize=12)
    ax2.set_ylabel('Deletions Per Second (DPS)', fontweight='bold', fontsize=12)
    ax2.set_yscale('log')
    ax2.grid(True, alpha=0.3, linestyle='--', which='both')
    ax2.set_title('Deletion Throughput', fontweight='bold', fontsize=12)
    
    # Format x-axis to show only integer batch numbers
    from matplotlib.ticker import MaxNLocator
    ax2.xaxis.set_major_locator(MaxNLocator(integer=True))

    # Create a single legend from plotted lines (includes rebuild strategies).
    handles, labels = ax1.get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc='upper left', bbox_to_anchor=(0.08, 0.98), ncol=1, fontsize=11, framealpha=0.95)

    plt.tight_layout()
    out_path = output_dir / 'batch_performance_medium_delete.png'
    plt.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    logger.info(f'Saved medium-delete visualization: {out_path}')

    # Generate statistics
    stats_lines = ['=== Medium-Delete Batch Performance Statistics ===\n']
    for impl_key in sorted(all_data.keys()):
        if '__' in impl_key:
            base, strat = impl_key.split('__', 1)
            stats_lines.append(f'\n{base.upper()} - {strat}:')
        else:
            stats_lines.append(f'\n{impl_key.upper()}:')
        
        for dataset_name, batch_map in all_data[impl_key].items():
            batches = sorted(batch_map.keys())
            if not batches:
                continue
            
            recall_vals = [batch_map[b]['recall'] for b in batches if pd.notna(batch_map[b]['recall'])]
            qps_vals = [batch_map[b]['qps'] for b in batches if pd.notna(batch_map[b]['qps'])]
            dps_vals = [batch_map[b].get('dps', np.nan) for b in batches if pd.notna(batch_map[b].get('dps'))]
            
            stats_lines.append(f'  {dataset_name}:')
            if recall_vals:
                stats_lines.append(f'    Recall: min={min(recall_vals):.4f}, max={max(recall_vals):.4f}, mean={np.mean(recall_vals):.4f}')
            if qps_vals:
                stats_lines.append(f'    QPS: min={min(qps_vals):.1f}, max={max(qps_vals):.1f}, mean={np.mean(qps_vals):.1f}')
            if dps_vals:
                stats_lines.append(f'    DPS: min={min(dps_vals):.1f}, max={max(dps_vals):.1f}, mean={np.mean(dps_vals):.1f}')
            stats_lines.append(f'    Batches: {batches}')
    
    stats_path = output_dir / 'batch_performance_medium_delete_statistics.txt'
    with open(stats_path, 'w') as f:
        f.write('\n'.join(stats_lines))
    logger.info(f'Saved statistics: {stats_path}')

    # Create separate zoomed plot for rebuild strategies if rust data exists
    if rust_recall_all:
        fig_zoom, ax_zoom = plt.subplots(1, 1, figsize=(10, 7))
        
        # Plot rust strategies
        for index_type in sorted(all_data.keys()):
            if '__' not in index_type:
                continue
            base, strat = index_type.split('__', 1)
            if base != 'rust':
                continue
            color = strategy_color_map.get(base, {}).get(strat, '#000000')
            display_name = f"DLI ({strat})"
            for dataset_name, batch_map in all_data[index_type].items():
                batches = sorted(batch_map.keys())
                recall_vals = [batch_map[b]['recall'] for b in batches]
                qps_vals = [batch_map[b]['qps'] for b in batches]
                ax_zoom.plot(recall_vals, qps_vals, marker='o', markersize=8, linewidth=2, label=display_name, color=color, alpha=0.95)
                valid_zoom = [(r, q) for r, q in zip(recall_vals, qps_vals) if pd.notna(r) and pd.notna(q)]
                if valid_zoom:
                    start_r, start_q = valid_zoom[0]
                    end_r, end_q = valid_zoom[-1]
                    ax_zoom.scatter(start_r, start_q, s=150, marker='D', facecolors='white', edgecolors=color, linewidths=1.6, zorder=5)
                    ax_zoom.scatter(end_r, end_q, s=220, marker='*', facecolors=color, edgecolors='black', linewidths=1.0, zorder=6)
                    ax_zoom.annotate('start', xy=(start_r, start_q), xytext=(6, 6), textcoords='offset points', fontsize=8, fontweight='bold', color=color, ha='left', va='bottom', zorder=7)
                    ax_zoom.annotate('end', xy=(end_r, end_q), xytext=(6, -8), textcoords='offset points', fontsize=8, fontweight='bold', color=color, ha='left', va='top', zorder=7)
        
        ax_zoom.set_xlim(zoom_recall_min, zoom_recall_max)
        ax_zoom.set_ylim(zoom_qps_min, zoom_qps_max)
        ax_zoom.set_xlabel('Recall', fontweight='bold', fontsize=13)
        ax_zoom.set_ylabel('Search Throughput (QPS)', fontweight='bold', fontsize=13)
        ax_zoom.set_yscale('log')
        ax_zoom.grid(True, alpha=0.3, linestyle='--', which='both')
        ax_zoom.legend(loc='best', fontsize=12, framealpha=0.95)
        ax_zoom.set_title('DLI Rebuild Strategies (Zoomed)', fontweight='bold', fontsize=14)
        
        plt.tight_layout()
        zoom_out_path = output_dir / 'batch_performance_medium_delete_rebuild_strategies_zoom.png'
        plt.savefig(zoom_out_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()
        logger.info(f'Saved rebuild strategies zoom: {zoom_out_path}')



def visualize_dynamic_delete_strategy_grid(experiment_dir: Path) -> None:
    """
    Visualize dynamic-delete recall parity using a symmetrical reflection plot.

    Layout:
    - Single timeline chart (batch on X-axis)
    - Horizontal mirror baseline at recall=0.80
    - Python recall is rendered above baseline
    - Rust recall is mirrored below baseline
    - One color per rebuild strategy
    """
    output_dir = experiment_dir / 'visualization'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    dynamic_delete_root = experiment_dir / 'dynamic-delete'
    if not dynamic_delete_root.exists():
        logger.warning(f'Dynamic delete directory not found: {dynamic_delete_root}')
        return

    strategies = ['basicRebuild', 'greedyRebuild', 'noRebuild']
    config_prefix = 'bs_10_10k_10M_constant_random'
    baseline_recall = 0.80

    strategy_colors = {
        'basicRebuild': '#1f77b4',
        'greedyRebuild': '#2ca02c',
        'noRebuild': '#d62728',
    }

    def load_latest_batch_rows(csv_path: Path) -> pd.DataFrame:
        if not csv_path.exists():
            return pd.DataFrame()
        df = pd.read_csv(csv_path)
        if 'batch' not in df.columns:
            logger.warning(f"'batch' column missing in {csv_path}")
            return pd.DataFrame()
        df = df.reset_index(drop=True)
        df['__row_order'] = np.arange(len(df))
        return df.sort_values('__row_order').drop_duplicates('batch', keep='last').drop(columns='__row_order')

    fig, ax = plt.subplots(figsize=(16, 9))
    plotted_any = False
    strategy_stats: dict[str, dict[str, float | int | list[int]]] = {}

    for strategy in strategies:
        python_dir = dynamic_delete_root / f'{config_prefix}_python_{strategy}'
        rust_dir = dynamic_delete_root / f'{config_prefix}_rust_{strategy}'
        if not python_dir.exists() or not rust_dir.exists():
            logger.warning(f'Missing directories for strategy {strategy}')
            continue

        python_search = load_latest_batch_rows(python_dir / 'search_df.csv')
        rust_search = load_latest_batch_rows(rust_dir / 'search_df.csv')
        if python_search.empty or rust_search.empty:
            logger.warning(f'Missing search data for strategy {strategy}')
            continue

        if 'avg_recall' not in python_search.columns or 'avg_recall' not in rust_search.columns:
            logger.warning(f"'avg_recall' missing for strategy {strategy}")
            continue

        python_map = {int(r['batch']): float(r['avg_recall']) / 100.0 for _, r in python_search.iterrows() if pd.notna(r['avg_recall'])}
        rust_map = {int(r['batch']): float(r['avg_recall']) / 100.0 for _, r in rust_search.iterrows() if pd.notna(r['avg_recall'])}

        common_batches = sorted(set(python_map.keys()) & set(rust_map.keys()))
        common_batches = [b for b in common_batches if 1 <= b <= 20]
        if not common_batches:
            logger.warning(f'No common batches in range 1..20 for strategy {strategy}')
            continue

        x = np.array(common_batches)
        python_recall = np.array([python_map[b] for b in common_batches])
        rust_recall = np.array([rust_map[b] for b in common_batches])
        rust_mirrored = 2 * baseline_recall - rust_recall
        abs_diff = np.abs(python_recall - rust_recall)

        strategy_stats[strategy] = {
            'n_batches': int(len(common_batches)),
            'batch_start': int(common_batches[0]),
            'batch_end': int(common_batches[-1]),
            'python_initial': float(python_recall[0]),
            'python_final': float(python_recall[-1]),
            'python_mean': float(np.nanmean(python_recall)),
            'python_min': float(np.nanmin(python_recall)),
            'python_max': float(np.nanmax(python_recall)),
            'rust_initial': float(rust_recall[0]),
            'rust_final': float(rust_recall[-1]),
            'rust_mean': float(np.nanmean(rust_recall)),
            'rust_min': float(np.nanmin(rust_recall)),
            'rust_max': float(np.nanmax(rust_recall)),
            'mean_abs_diff': float(np.nanmean(abs_diff)),
            'max_abs_diff': float(np.nanmax(abs_diff)),
            'batches': [int(b) for b in common_batches],
        }

        color = strategy_colors.get(strategy, '#333333')

        # Python (top, solid)
        ax.fill_between(x, baseline_recall, python_recall, color=color, alpha=0.18)
        ax.plot(x, python_recall, color=color, linewidth=2.3, linestyle='-')

        # Rust (bottom, mirrored, dashed)
        ax.fill_between(x, baseline_recall, rust_mirrored, color=color, alpha=0.18)
        ax.plot(x, rust_mirrored, color=color, linewidth=2.3, linestyle='--')
        plotted_any = True

    if not plotted_any:
        logger.warning('No data found for reflection plot')
        plt.close()
        return

    ax.axhline(baseline_recall, color='black', linewidth=1.2, alpha=0.9)

    # Y ticks are symmetric around baseline; bottom labels are mapped back to Rust recall values.
    recall_ticks = [0.80, 0.85, 0.90, 0.95, 1.00]
    upper_ticks = recall_ticks
    lower_ticks = [2 * baseline_recall - r for r in recall_ticks[1:]]
    yticks = sorted(lower_ticks + upper_ticks)
    ytick_labels = []
    for y in yticks:
        if y >= baseline_recall:
            ytick_labels.append(f'{y:.2f}')
        else:
            ytick_labels.append(f'{(2 * baseline_recall - y):.2f}')

    ax.set_yticks(yticks)
    ax.set_yticklabels(ytick_labels)
    ax.set_ylim(2 * baseline_recall - 1.0 - 0.01, 1.0 + 0.01)
    ax.set_xlim(1, 20)
    ax.set_xticks(list(range(1, 21)))

    ax.set_xlabel('Batch Sequence', fontweight='bold', fontsize=12)
    ax.set_title('Symmetrical Reflection Plot: Python vs Rust Recall by Strategy', fontweight='bold', fontsize=14)
    ax.grid(True, alpha=0.25, linestyle='--')

    ax.text(0.01, 0.95, 'Python Recall (top)', transform=ax.transAxes, fontsize=11, fontweight='bold', va='top')
    ax.text(0.01, 0.05, 'Rust Recall (bottom, mirrored)', transform=ax.transAxes, fontsize=11, fontweight='bold', va='bottom')

    strategy_handles = [
        Line2D([0], [0], color=strategy_colors[s], lw=2.5, linestyle='-', label=s)
        for s in strategies if s in strategy_colors
    ]
    style_handles = [
        Line2D([0], [0], color='black', lw=2.5, linestyle='-', label='Python'),
        Line2D([0], [0], color='black', lw=2.5, linestyle='--', label='Rust (mirrored)'),
    ]

    legend1 = ax.legend(handles=strategy_handles, title='Strategies', loc='upper right', framealpha=0.95)
    ax.add_artist(legend1)
    ax.legend(handles=style_handles, title='Implementation', loc='lower right', framealpha=0.95)

    plt.tight_layout()
    output_path = output_dir / 'dynamic_delete_reflection_plot.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    logger.info(f'Saved dynamic delete reflection plot to {output_path}')
    plt.close()

    stats_lines = [
        'DYNAMIC DELETE REFLECTION PLOT - STATISTICS',
        '=' * 90,
        '',
        f'Configuration Prefix: {config_prefix}',
        f'Mirror Baseline Recall: {baseline_recall:.2f}',
        f'Strategies Evaluated: {", ".join(strategies)}',
        '',
        '-' * 90,
        'PER-STRATEGY RESULTS',
        '-' * 90,
    ]

    for strategy in strategies:
        if strategy not in strategy_stats:
            stats_lines.extend([
                '',
                f'{strategy}: no valid data found',
            ])
            continue

        st = strategy_stats[strategy]
        stats_lines.extend([
            '',
            f'{strategy}:',
            f"  Batches: {st['n_batches']} ({st['batch_start']}..{st['batch_end']})",
            f"  Python Recall: initial={st['python_initial']:.6f}, final={st['python_final']:.6f}, mean={st['python_mean']:.6f}, min={st['python_min']:.6f}, max={st['python_max']:.6f}",
            f"  Rust Recall:   initial={st['rust_initial']:.6f}, final={st['rust_final']:.6f}, mean={st['rust_mean']:.6f}, min={st['rust_min']:.6f}, max={st['rust_max']:.6f}",
            f"  |Python-Rust|: mean={st['mean_abs_diff']:.6f}, max={st['max_abs_diff']:.6f}",
            f"  Batch IDs: {st['batches']}",
        ])

    valid_stats = [strategy_stats[s] for s in strategies if s in strategy_stats]
    if valid_stats:
        all_python_means = [s['python_mean'] for s in valid_stats]
        all_rust_means = [s['rust_mean'] for s in valid_stats]
        all_mean_abs_diffs = [s['mean_abs_diff'] for s in valid_stats]
        all_max_abs_diffs = [s['max_abs_diff'] for s in valid_stats]
        total_batches = int(sum(s['n_batches'] for s in valid_stats))

        stats_lines.extend([
            '',
            '=' * 90,
            'AGGREGATE SUMMARY',
            '=' * 90,
            f'Total plotted batches across strategies: {total_batches}',
            f'Python recall mean (avg of strategy means): {np.mean(all_python_means):.6f}',
            f'Rust recall mean (avg of strategy means):   {np.mean(all_rust_means):.6f}',
            f'Mean |Python-Rust| (avg of strategy means): {np.mean(all_mean_abs_diffs):.6f}',
            f'Worst-case |Python-Rust| (max across strategies): {np.max(all_max_abs_diffs):.6f}',
        ])

    stats_path = output_dir / 'dynamic_delete_reflection_plot_statistics.txt'
    with open(stats_path, 'w') as f:
        f.write('\n'.join(stats_lines))
    logger.info(f'Saved dynamic delete reflection statistics to {stats_path}')


def visualize_dynamic_delete_speedup_ratio_trellis(experiment_dir: Path) -> None:
    """
    Visualize relative Rust speedup over Python for dynamic-delete throughput.

    Layout:
    - 1x3 trellis (one panel per rebuild strategy)
    - X-axis: Batch sequence (1..20)
    - Y-axis: Speedup multiplier (Rust / Python)
    - Baseline: thick horizontal line at 1x
    - Two lines per panel: IPS speedup and DPS speedup
    """
    output_dir = experiment_dir / 'visualization'
    output_dir.mkdir(parents=True, exist_ok=True)

    dynamic_delete_root = experiment_dir / 'dynamic-delete'
    if not dynamic_delete_root.exists():
        logger.warning(f'Dynamic delete directory not found: {dynamic_delete_root}')
        return

    strategies = ['basicRebuild', 'greedyRebuild', 'noRebuild']
    config_prefix = 'bs_10_10k_10M_constant_random'

    def load_latest_batch_rows(csv_path: Path) -> pd.DataFrame:
        if not csv_path.exists():
            return pd.DataFrame()
        df = pd.read_csv(csv_path)
        if 'batch' not in df.columns:
            logger.warning(f"'batch' column missing in {csv_path}")
            return pd.DataFrame()
        df = df.reset_index(drop=True)
        df['__row_order'] = np.arange(len(df))
        return df.sort_values('__row_order').drop_duplicates('batch', keep='last').drop(columns='__row_order')

    def load_throughput_map(csv_path: Path, preferred_col_tokens: tuple[str, ...]) -> dict[int, float]:
        """Load per-batch throughput from CSV, preferring n_object_operations / total_time when present."""
        df = load_latest_batch_rows(csv_path)
        if df.empty:
            return {}

        throughput_map: dict[int, float] = {}

        use_computed_rate = 'n_object_operations' in df.columns and 'total_time' in df.columns
        throughput_col = next(
            (
                c for c in df.columns
                if c != 'batch' and any(token in c.lower() for token in preferred_col_tokens)
            ),
            None,
        )

        for _, row in df.iterrows():
            batch = int(row['batch'])
            value = np.nan

            if use_computed_rate:
                n_ops = row.get('n_object_operations')
                total_time = row.get('total_time')
                try:
                    if pd.notna(n_ops) and pd.notna(total_time) and float(total_time) > 0:
                        value = float(n_ops) / float(total_time)
                except Exception:
                    value = np.nan

            if pd.isna(value) and throughput_col and pd.notna(row.get(throughput_col)):
                try:
                    value = float(row.get(throughput_col))
                except Exception:
                    value = np.nan

            throughput_map[batch] = value

        return throughput_map

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.8), sharey=True)
    if not isinstance(axes, np.ndarray):
        axes = np.array([axes])

    panel_stats: dict[str, dict[str, float | int | list[int]]] = {}
    plotted_any = False

    for ax, strategy in zip(axes, strategies):
        py_dir = dynamic_delete_root / f'{config_prefix}_python_{strategy}'
        rs_dir = dynamic_delete_root / f'{config_prefix}_rust_{strategy}'

        if not py_dir.exists() or not rs_dir.exists():
            logger.warning(f'Missing directories for strategy {strategy}')
            ax.set_title(strategy)
            ax.text(0.5, 0.5, 'Missing data', transform=ax.transAxes, ha='center', va='center')
            continue

        py_ips = load_throughput_map(
            py_dir / 'build_insert_df.csv',
            ('inserts_per_second', 'inserts_per_sec', 'ips', 'throughput'),
        )
        rs_ips = load_throughput_map(
            rs_dir / 'build_insert_df.csv',
            ('inserts_per_second', 'inserts_per_sec', 'ips', 'throughput'),
        )
        py_dps = load_throughput_map(
            py_dir / 'build_delete_df.csv',
            ('deletions_per_second', 'deletes_per_second', 'dps', 'throughput'),
        )
        rs_dps = load_throughput_map(
            rs_dir / 'build_delete_df.csv',
            ('deletions_per_second', 'deletes_per_second', 'dps', 'throughput'),
        )

        common_ips_batches = sorted(set(py_ips.keys()) & set(rs_ips.keys()))
        common_dps_batches = sorted(set(py_dps.keys()) & set(rs_dps.keys()))
        common_ips_batches = [b for b in common_ips_batches if 1 <= b <= 20]
        common_dps_batches = [b for b in common_dps_batches if 1 <= b <= 20]

        ips_x = []
        ips_ratio = []
        for b in common_ips_batches:
            py_val = py_ips.get(b, np.nan)
            rs_val = rs_ips.get(b, np.nan)
            if pd.notna(py_val) and pd.notna(rs_val) and float(py_val) > 0:
                ips_x.append(int(b))
                ips_ratio.append(float(rs_val) / float(py_val))

        dps_x = []
        dps_ratio = []
        for b in common_dps_batches:
            py_val = py_dps.get(b, np.nan)
            rs_val = rs_dps.get(b, np.nan)
            if pd.notna(py_val) and pd.notna(rs_val) and float(py_val) > 0:
                dps_x.append(int(b))
                dps_ratio.append(float(rs_val) / float(py_val))

        ax.axhline(1.0, color='black', linewidth=2.6, alpha=0.95, label='1x baseline')

        if ips_x:
            ax.plot(
                ips_x,
                ips_ratio,
                color='#1f77b4',
                marker='o',
                markersize=6,
                linewidth=2.2,
                label='IPS speedup',
            )
            plotted_any = True

        if dps_x:
            ax.plot(
                dps_x,
                dps_ratio,
                color='#d62728',
                marker='s',
                markersize=6,
                linewidth=2.2,
                linestyle='--',
                label='DPS speedup',
            )
            plotted_any = True

        all_ratios = ips_ratio + dps_ratio
        if all_ratios:
            panel_stats[strategy] = {
                'n_ips_batches': int(len(ips_ratio)),
                'n_dps_batches': int(len(dps_ratio)),
                'mean_ips_ratio': float(np.nanmean(ips_ratio)) if ips_ratio else np.nan,
                'max_ips_ratio': float(np.nanmax(ips_ratio)) if ips_ratio else np.nan,
                'min_ips_ratio': float(np.nanmin(ips_ratio)) if ips_ratio else np.nan,
                'mean_dps_ratio': float(np.nanmean(dps_ratio)) if dps_ratio else np.nan,
                'max_dps_ratio': float(np.nanmax(dps_ratio)) if dps_ratio else np.nan,
                'min_dps_ratio': float(np.nanmin(dps_ratio)) if dps_ratio else np.nan,
                'max_overall_ratio': float(np.nanmax(all_ratios)),
                'min_overall_ratio': float(np.nanmin(all_ratios)),
                'ips_batches': ips_x,
                'dps_batches': dps_x,
            }

        ax.set_title(f'{strategy}', fontweight='bold', fontsize=12)
        ax.set_xlim(1, 20)
        ax.set_xticks(list(range(1, 21)))
        ax.grid(True, alpha=0.25, linestyle='--')
        ax.set_xlabel('Batch Sequence', fontweight='bold', fontsize=11)

    if not plotted_any:
        logger.warning('No valid throughput ratio data found for speedup trellis plot')
        plt.close()
        return

    axes[0].set_ylabel('Speedup Multiplier (Rust / Python)', fontweight='bold', fontsize=11)
    fig.suptitle('Relative Speedup Plot (Ratio Chart): IPS and DPS by Rebuild Strategy', fontweight='bold', fontsize=14)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=3, fontsize=14, framealpha=0.95, bbox_to_anchor=(0.5, 0.95))

    plt.tight_layout(rect=[0, 0, 1, 0.90])
    output_path = output_dir / 'dynamic_delete_speedup_ratio_trellis.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    logger.info(f'Saved dynamic delete speedup trellis plot to {output_path}')
    plt.close()

    stats_lines = [
        'DYNAMIC DELETE SPEEDUP RATIO TRELLIS - STATISTICS',
        '=' * 90,
        '',
        f'Configuration Prefix: {config_prefix}',
        'Speedup Definition: Rust Throughput / Python Throughput',
        'Baseline Interpretation: 1x means equal throughput',
        '',
        '-' * 90,
        'PER-STRATEGY RESULTS',
        '-' * 90,
    ]

    for strategy in strategies:
        if strategy not in panel_stats:
            stats_lines.extend([
                '',
                f'{strategy}: no valid ratio data found',
            ])
            continue

        st = panel_stats[strategy]

        def fmt(v: float) -> str:
            return f'{v:.6f}x' if pd.notna(v) else 'n/a'

        stats_lines.extend([
            '',
            f'{strategy}:',
            f"  IPS batches: {st['n_ips_batches']} | Batch IDs: {st['ips_batches']}",
            f"  IPS ratio: mean={fmt(st['mean_ips_ratio'])}, min={fmt(st['min_ips_ratio'])}, max={fmt(st['max_ips_ratio'])}",
            f"  DPS batches: {st['n_dps_batches']} | Batch IDs: {st['dps_batches']}",
            f"  DPS ratio: mean={fmt(st['mean_dps_ratio'])}, min={fmt(st['min_dps_ratio'])}, max={fmt(st['max_dps_ratio'])}",
            f"  Overall ratio envelope: min={fmt(st['min_overall_ratio'])}, max={fmt(st['max_overall_ratio'])}",
        ])

    valid = [panel_stats[s] for s in strategies if s in panel_stats]
    if valid:
        mean_ips_all = [s['mean_ips_ratio'] for s in valid if pd.notna(s['mean_ips_ratio'])]
        mean_dps_all = [s['mean_dps_ratio'] for s in valid if pd.notna(s['mean_dps_ratio'])]
        max_overall = max(float(s['max_overall_ratio']) for s in valid)
        min_overall = min(float(s['min_overall_ratio']) for s in valid)
        total_ips = int(sum(int(s['n_ips_batches']) for s in valid))
        total_dps = int(sum(int(s['n_dps_batches']) for s in valid))

        stats_lines.extend([
            '',
            '=' * 90,
            'AGGREGATE SUMMARY',
            '=' * 90,
            f'Total IPS ratio points: {total_ips}',
            f'Total DPS ratio points: {total_dps}',
            f"Average IPS speedup (across strategies): {np.mean(mean_ips_all):.6f}x" if mean_ips_all else 'Average IPS speedup (across strategies): n/a',
            f"Average DPS speedup (across strategies): {np.mean(mean_dps_all):.6f}x" if mean_dps_all else 'Average DPS speedup (across strategies): n/a',
            f'Global minimum speedup observed: {min_overall:.6f}x',
            f'Global maximum speedup observed: {max_overall:.6f}x',
        ])

    stats_path = output_dir / 'dynamic_delete_speedup_ratio_trellis_statistics.txt'
    with open(stats_path, 'w') as f:
        f.write('\n'.join(stats_lines))
    logger.info(f'Saved dynamic delete speedup trellis statistics to {stats_path}')


def _visualize_batch_performance(
    experiment_dir: Path,
    *,
    include_clustered: bool | None,
    split_by_dataset: bool = False,
    output_stem: str,
    stats_stem: str,
    plot_title_suffix: str,
    stats_header: str,
) -> None:
    """Shared renderer for clustered and non-clustered batch performance plots."""
    # Index colors and markers consistent with other visualizations
    index_colors = INDEX_COLORS
    index_display_names = INDEX_LABELS
    dataset_markers = DATASET_MARKERS
    dataset_linestyles = DATASET_LINESTYLES
    
    # Find all dataset configurations
    experiments_root = experiment_dir / 'dynamic'
    if not experiments_root.exists():
        logger.warning(f'Dynamic directory not found: {experiments_root}')
        return
    
    # Collect all data: {index_type: {dataset_name: {batch_num: {qps, recall}}}}
    all_data = {}
    batch_numbers_all = set()
    
    for index_dir in sorted(experiments_root.glob('*/bs_*10_10k*')):
        if not index_dir.is_dir():
            continue

        is_clustered = '_clustered' in index_dir.name
        if include_clustered is not None and include_clustered != is_clustered:
            continue
        
        parent = index_dir.parent.name  # rust, lmi, ivflat, python
        config_name = index_dir.name     # bs_10_10k_10M, etc.
        
        # Skip python implementation
        if parent == 'python':
            continue
        
        # Parse dataset from config name (e.g., bs_10_10k_10M -> 10M)
        parts = config_name.split('_')
        if len(parts) >= 3:
            dataset_name = '_'.join(parts[3:]) if len(parts) > 3 else 'unknown'
        else:
            continue
        
        # Load search_df.csv for this index/dataset combination
        search_df_file = index_dir / 'search_df.csv'
        if not search_df_file.exists():
            continue
        
        try:
            df = pd.read_csv(search_df_file)
            # Keep only the lastly added record for each unique batch to avoid mixing
            # simultaneous experiment runs. Preserve file order and take the final
            # row for each `batch` group (last appended entry).
            if 'batch' in df.columns:
                seen_batches = df['batch'].tolist()
                unique_batches = list(dict.fromkeys(seen_batches))
                duplicate_batch_counts = df['batch'].value_counts()
                duplicate_batches = [int(batch) for batch, count in duplicate_batch_counts.items() if count > 1]
                df = df.reset_index(drop=True)
                df['__row_order'] = np.arange(len(df))
                df = df.sort_values('__row_order').drop_duplicates('batch', keep='last').drop(columns='__row_order')
            else:
                continue
            batch_data = {}  # {batch_num: {'qps': qps, 'recall': recall}}

            for _, row in df.iterrows():
                batch_num = int(row['batch'])
                batch_numbers_all.add(batch_num)
                
                # Use queries_per_second if available, otherwise calculate from avg_search_time
                qps = row['queries_per_second']
                
                # Get average recall and normalize from 0-100 to 0-1
                avg_recall = row['avg_recall']
                avg_recall = avg_recall / 100.0
                
                # Ensure values are valid numbers
                qps = qps if pd.notna(qps) else np.nan
                avg_recall = avg_recall if pd.notna(avg_recall) else np.nan
                
                batch_data[batch_num] = {
                    'qps': qps,
                    'recall': avg_recall,
                }
            
            # Store batch data
            if batch_data:
                if parent not in all_data:
                    all_data[parent] = {}
                all_data[parent][dataset_name] = batch_data
                
        except Exception as e:
            logger.warning(f'Error loading {search_df_file}: {e}')
            continue
    
    if not all_data:
        logger.error('No batch performance data found')
        return
    # Get all unique datasets
    all_datasets = set()
    for datasets in all_data.values():
        all_datasets.update(datasets.keys())
    all_datasets = sorted(list(all_datasets))
    # Filter out clustered variant and the large 10M dataset for these visuals
    all_datasets = [ds for ds in all_datasets if ds not in ('10M_clustered', '10M')]
    
    batch_numbers = sorted(list(batch_numbers_all))
    
    # Create single figure with all datasets
    output_dir = experiment_dir / 'visualization'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if split_by_dataset:
        # Trajectory/Phase-Space Plot: one subplot per dataset.
        # Within each subplot, X=Recall (linear), Y=QPS (log).
        num_datasets = len(all_datasets)
        if num_datasets == 0:
            logger.error('No datasets to plot')
            return

        # Calculate global recall range for shared x-axis
        global_recall_min, global_recall_max = 0.0, 1.0
        for index_type in all_data.values():
            for dataset_name in all_datasets:
                if dataset_name in index_type:
                    batch_data = index_type[dataset_name]
                    for bn in batch_numbers:
                        if bn in batch_data:
                            recall = batch_data[bn]['recall']
                            if pd.notna(recall):
                                global_recall_min = min(global_recall_min, recall)
                                global_recall_max = max(global_recall_max, recall)

        # Arrange datasets into a fixed 2x2 grid (exclude 10M). This keeps layout
        # consistent for publication figures and matches other visualizations.
        datasets_to_plot = all_datasets
        if not datasets_to_plot:
            logger.error('No datasets to plot')
            return

        # Prefer exactly four plots laid out as 2x2; if fewer are present, hide extras.
        n_rows, n_cols = 2, 2
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 10), squeeze=False)

        for dataset_idx, dataset_name in enumerate(datasets_to_plot[:4]):
            row = dataset_idx // n_cols
            col = dataset_idx % n_cols
            ax = axes[row][col]
            dataset_has_data = False

            for index_type in sorted(all_data.keys()):
                if dataset_name not in all_data[index_type]:
                    continue

                batch_data = all_data[index_type][dataset_name]
                color = index_colors.get(index_type, '#000000')
                display_name = index_display_names.get(index_type, index_type.upper())

                recall_values = []
                qps_values = []
                valid_batches = []

                for bn in batch_numbers:
                    if bn in batch_data:
                        recall_values.append(batch_data[bn]['recall'])
                        qps_values.append(batch_data[bn]['qps'])
                        valid_batches.append(bn)

                if not recall_values:
                    continue

                dataset_has_data = True
                recall_array = np.array(recall_values)
                qps_array = np.array(qps_values)

                label = f'{display_name}'
                ax.plot(
                    recall_array,
                    qps_array,
                    marker='o',
                    markersize=7,
                    linewidth=2.2,
                    label=label,
                    color=color,
                    alpha=0.88,
                    markeredgecolor='black',
                    markeredgewidth=0.8,
                )

                # Make the start and end points stand out so the trajectory direction is easier to read.
                ax.scatter(
                    recall_array[0],
                    qps_array[0],
                    s=180,
                    marker='D',
                    facecolors='white',
                    edgecolors=color,
                    linewidths=2.0,
                    zorder=5,
                )
                ax.annotate(
                    'start',
                    xy=(recall_array[0], qps_array[0]),
                    xytext=(8, 8),
                    textcoords='offset points',
                    fontsize=8,
                    fontweight='bold',
                    color=color,
                    ha='left',
                    va='bottom',
                    zorder=7,
                )
                ax.scatter(
                    recall_array[-1],
                    qps_array[-1],
                    s=260,
                    marker='*',
                    facecolors=color,
                    edgecolors='black',
                    linewidths=1.2,
                    zorder=6,
                )
                ax.annotate(
                    'end',
                    xy=(recall_array[-1], qps_array[-1]),
                    xytext=(8, -10),
                    textcoords='offset points',
                    fontsize=8,
                    fontweight='bold',
                    color=color,
                    ha='left',
                    va='top',
                    zorder=7,
                )

                if len(recall_array) > 1:
                    ax.annotate(
                        '',
                        xy=(recall_array[-1], qps_array[-1]),
                        xytext=(recall_array[-2], qps_array[-2]),
                        arrowprops=dict(arrowstyle='->', lw=2.2, color=color, alpha=0.85),
                    )

                ax.text(
                    recall_array[-1],
                    qps_array[-1],
                    f'  B{valid_batches[-1]}',
                    fontsize=8,
                    color=color,
                    va='center',
                    alpha=0.9,
                )

            ax.set_yscale('log')
            # Only show x-axis label on the last (lowest) plot
            if dataset_idx == num_datasets - 1:
                ax.set_xlabel('Recall', fontweight='bold', fontsize=12)
            ax.set_ylabel('Search Throughput (QPS)', fontweight='bold', fontsize=12)
            # Set shared x-axis limits
            ax.set_xlim(global_recall_min - 0.02, global_recall_max + 0.02)
            # Map dataset name to human-readable form
            display_dataset_name = DATASET_NAMES.get(dataset_name, dataset_name)
            ax.set_title(f'{display_dataset_name} - Trajectory Plot', fontweight='bold', fontsize=13)
            ax.grid(True, alpha=0.3, linestyle='--', which='both')

            if not dataset_has_data:
                ax.text(0.5, 0.5, 'No data available', transform=ax.transAxes, ha='center', va='center')

        # Create a single legend for the entire figure (top center).
        legend_index_order = ['rust', 'lmi', 'ivflat']
        proxies = []
        proxy_labels = []
        for idx_key in legend_index_order:
            color = INDEX_COLORS.get(idx_key, '#000000')
            label = INDEX_LABELS.get(idx_key, idx_key)
            proxies.append(Line2D([0], [0], marker='o', color=color, markerfacecolor=color, markersize=8, linestyle=''))
            proxy_labels.append(label)

        if proxies:
            fig.legend(
                proxies,
                proxy_labels,
                loc='upper center',
                bbox_to_anchor=(0.5, 0.965),
                ncol=3,
                fontsize=11,
                framealpha=0.95,
            )

        # Add a single, figure-level title describing all 4 trajectory subplots.
        fig.suptitle(
            f'Batch Performance Trajectories {plot_title_suffix}',
            fontweight='bold',
            fontsize=14,
            y=0.985,
        )

        # For any subplot positions without data, set a fallback human-readable
        # title and display a 'No data available' message so all 4 subplots have titles.
        fallback_order = ['deep1b', 'imagenet', '100M', 'llama']
        # Remove excluded dataset (10M) if present
        fallback_order = [k for k in fallback_order if k != '10M']
        for pos in range(n_rows * n_cols):
            r = pos // n_cols
            c = pos % n_cols
            ax = axes[r][c]
            if pos < len(datasets_to_plot):
                # already titled during plotting
                continue
            # assign fallback display name for empty subplot positions
            try:
                key = fallback_order[pos]
                display_title = DATASET_NAMES.get(key, key)
            except Exception:
                display_title = 'No dataset'
            ax.set_title(f'{display_title} - Trajectory Plot', fontweight='bold', fontsize=13)
            ax.text(0.5, 0.5, 'No data available', transform=ax.transAxes, ha='center', va='center')
            ax.set_xlabel('')
            ax.set_ylabel('Search Throughput (QPS)')
            ax.set_yscale('log')

        plt.tight_layout(rect=[0, 0, 1, 0.96])
        output_path = output_dir / f'{output_stem}_trajectory.png'
        plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
        logger.info(f'Saved trajectory plot to {output_path}')
        plt.close()
    else:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 11))
        
        # Plot each index and dataset combination
        for index_type in sorted(all_data.keys()):
            color = index_colors.get(index_type, '#000000')
            display_name = index_display_names.get(index_type, index_type.upper())
            
            for dataset_name in all_datasets:
                if dataset_name not in all_data[index_type]:
                    continue
                
                batch_data = all_data[index_type][dataset_name]
                
                # Get marker and linestyle for this dataset
                marker = dataset_markers.get(dataset_name, 'o')
                linestyle = dataset_linestyles.get(dataset_name, '-')
                
                # Prepare QPS data
                qps_values = []
                recall_values = []
                valid_batches = []
                
                for bn in batch_numbers:
                    if bn in batch_data:
                        qps_values.append(batch_data[bn]['qps'])
                        recall_values.append(batch_data[bn]['recall'])
                        valid_batches.append(bn)
                
                # Convert to numpy arrays for proper handling of NaN
                qps_array = np.array(qps_values)
                recall_array = np.array(recall_values)
                batch_array = np.array(valid_batches)
                
                # Create legend label combining index and dataset
                label = f'{display_name} ({dataset_name})'
                
                # Top chart: QPS with log scale
                ax1.plot(batch_array, qps_array, marker=marker, linestyle=linestyle, linewidth=2.5, markersize=9,
                        label=label, color=color, alpha=0.85, markeredgecolor='black', markeredgewidth=0.8)
                
                # Bottom chart: Recall with linear scale
                ax2.plot(batch_array, recall_array, marker=marker, linestyle=linestyle, linewidth=2.5, markersize=9,
                        label=label, color=color, alpha=0.85, markeredgecolor='black', markeredgewidth=0.8)
        
        # Customize top plot (QPS)
        ax1.set_ylabel('Search Throughput (QPS)', fontweight='bold', fontsize=12)
        ax1.set_yscale('log')
        ax1.set_title(f'Batch Performance: QPS Comparison {plot_title_suffix}\n(Logarithmic Scale)', 
                     fontweight='bold', fontsize=14)
        ax1.grid(True, alpha=0.3, linestyle='--', which='both')
        ax1.legend(fontsize=10, framealpha=0.95, loc='best', ncol=2)
        ax1.set_xlim(min(batch_numbers) - 0.5, max(batch_numbers) + 0.5)
        
        # Customize bottom plot (Recall)
        ax2.set_xlabel('Batch Number', fontweight='bold', fontsize=12)
        ax2.set_ylabel('Recall', fontweight='bold', fontsize=12)
        ax2.set_title(f'Batch Performance: Recall Comparison {plot_title_suffix}\n(Linear Scale)', 
                     fontweight='bold', fontsize=14)
        ax2.set_ylim(0.0, 1.05)
        ax2.grid(True, alpha=0.3, linestyle='--')
        ax2.legend(fontsize=10, framealpha=0.95, loc='best', ncol=2)
        ax2.set_xlim(min(batch_numbers) - 0.5, max(batch_numbers) + 0.5)
        
        # Set shared x-axis
        ax2.set_xticks(batch_numbers)
        ax1.set_xticks(batch_numbers)
        ax2.set_xticklabels([str(b) for b in batch_numbers])
        ax1.set_xticklabels([])  # Hide labels on top plot
        
        plt.tight_layout()
        
        # Save figure
        output_path = output_dir / f'{output_stem}.png'
        plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
        logger.info(f'Saved batch performance visualization to {output_path}')
        plt.close()
    
    # Generate statistics (works for both trajectory and dual-panel plots)
    stats_text = f"{stats_header}\n"
    stats_text += "=" * 90 + "\n\n"
    if split_by_dataset:
        stats_text += "VISUALIZATION (TRAJECTORY PLOT):\n"
        stats_text += "  Type: Phase-Space Trade-off Journey\n"
        stats_text += "  X-axis: Recall (linear, 0.0-1.0)\n"
        stats_text += "  Y-axis: Search Throughput (QPS) - Logarithmic Scale\n"
        stats_text += "  Each curve represents one dataset traced from Batch 1 to Batch " + str(max(batch_numbers)) + "\n"
        stats_text += "  Arrowheads indicate direction of batch progression (final batch marked with 'B' annotation)\n"
    else:
        stats_text += "VISUALIZATION (DUAL-PANEL PLOT):\n"
        stats_text += "  Type: Time-Series Performance Tracking\n"
        stats_text += "  Top panel: QPS vs Batch Number (Logarithmic Y-axis)\n"
        stats_text += "  Bottom panel: Recall vs Batch Number (Linear Y-axis, 0.0-1.05 range)\n"
    stats_text += "  Dataset Markers: " + ", ".join([f"{ds} ({dataset_markers.get(ds, 'o')})" for ds in all_datasets]) + "\n\n"
    stats_text += "INDEX IMPLEMENTATIONS (Colors):\n"
    for idx_type in sorted(all_data.keys()):
        display_name = index_display_names.get(idx_type, idx_type.upper())
        stats_text += f"  - {display_name}: {index_colors[idx_type]}\n"
    stats_text += "\n" + "=" * 90 + "\n\n"
    
    stats_text += "DETAILED RESULTS:\n"
    stats_text += "-" * 90 + "\n"
    
    for index_type in sorted(all_data.keys()):
        display_name = index_display_names.get(index_type, index_type.upper())
        stats_text += f"\n{display_name}:\n"
        
        for dataset_name in sorted(all_data[index_type].keys()):
            batch_data = all_data[index_type][dataset_name]
            stats_text += f"\n  {dataset_name}:\n"
            
            qps_values = [batch_data[bn]['qps'] for bn in sorted(batch_data.keys()) 
                         if not pd.isna(batch_data[bn]['qps'])]
            recall_values = [batch_data[bn]['recall'] for bn in sorted(batch_data.keys()) 
                            if not pd.isna(batch_data[bn]['recall'])]
            
            if qps_values:
                stats_text += f"    QPS:     Initial={qps_values[0]:.2f}, Final={qps_values[-1]:.2f}, "
                stats_text += f"Mean={np.nanmean(qps_values):.2f}, Min={np.nanmin(qps_values):.2f}, "
                stats_text += f"Max={np.nanmax(qps_values):.2f}\n"
            else:
                stats_text += f"    QPS:     No valid data\n"
            
            if recall_values:
                stats_text += f"    Recall:  Initial={recall_values[0]:.6f}, Final={recall_values[-1]:.6f}, "
                stats_text += f"Mean={np.nanmean(recall_values):.6f}, Min={np.nanmin(recall_values):.6f}, "
                stats_text += f"Max={np.nanmax(recall_values):.6f}\n"
            else:
                stats_text += f"    Recall:  No valid data\n"
    
    stats_file = output_dir / f'{stats_stem}.txt'
    with open(stats_file, 'w') as f:
        f.write(stats_text)
    logger.info(f'Wrote batch performance statistics to {stats_file}')


def visualize_index_comparison(
    experiment_dir: Path,
    *,
    allowed_impl_types: set[str] | None = None,
    allowed_datasets: set[str] | None = None,
    output_stem: str = 'index_comparison',
    stats_stem: str = 'index_comparison_statistics',
    title_suffix: str = '',
) -> None:
    """
    Visualize index comparison using a parameter sweep over n_candidates.

    Layout:
    - Top: QPS vs n_candidates (both logarithmic) to show speed degradation.
    - Bottom: Recall vs n_candidates (logarithmic x, linear y) to show quality saturation.

    Only includes results from configurations with suffix _10_10000 (arity=10, bucket_size=10000).
    """
    pareto_dir = experiment_dir / 'pareto_frontier'
    output_dir = experiment_dir / 'visualization'
    output_dir.mkdir(exist_ok=True)
    
    # Color mapping for index types
    index_colors = {**INDEX_COLORS, 'python': IMPL_COLORS['python'], 'rust-bulk': '#d62728'}
    
    # Display name mapping
    index_display_names = {**INDEX_LABELS, 'python': 'Python',
        'rust-bulk': 'Rust Bulk',
    }

    # Collect detailed sweep results:
    # {(impl_type, dataset, n_candidates): {'recall': avg_recall, 'qps': avg_qps}}
    results: dict[tuple[str, str, int], dict[str, float]] = {}
    for dataset_dir in sorted(pareto_dir.glob('*')):
        if not dataset_dir.is_dir() or dataset_dir == output_dir:
            continue
        
        dataset = dataset_dir.name
        if allowed_datasets is not None and dataset not in allowed_datasets:
            continue
        
        # Find all config directories matching _10_10000 suffix
        for config_dir in sorted(dataset_dir.glob('*_10_10000')):
            if not config_dir.is_dir():
                continue

            # Exclude Rust bulk runs unless explicitly requested.
            config_name = config_dir.name.lower()
            if config_name.startswith('rust_bulk_') or config_name.startswith('rust-bulk_'):
                if allowed_impl_types is None or 'rust-bulk' not in allowed_impl_types:
                    continue
            
            search_results_csv = config_dir / 'search_results.csv'
            if not search_results_csv.exists():
                logger.warning(f'Missing {search_results_csv}')
                continue
            
            try:
                df = pd.read_csv(search_results_csv)
                
                # Parse implementation type from directory name (e.g., "lmi_10_10000")
                impl_name = config_dir.name
                parts = impl_name.split('_')
                if len(parts) >= 3:
                    impl_type = parts[0].replace('rust_bulk', 'rust-bulk')
                    if allowed_impl_types is not None and impl_type not in allowed_impl_types:
                        continue

                    required_cols = {'n_candidates', 'avg_recall', 'queries_per_second'}
                    if not required_cols.issubset(df.columns):
                        logger.warning(
                            f'Missing required columns in {search_results_csv}. '
                            f'Expected {required_cols}, got {set(df.columns)}'
                        )
                        continue

                    # Keep one averaged point per n_candidates to make repeated runs robust.
                    sweep_df = (
                        df[['n_candidates', 'avg_recall', 'queries_per_second']]
                        .dropna(subset=['n_candidates'])
                        .groupby('n_candidates', as_index=False)
                        .mean()
                        .sort_values('n_candidates')
                    )

                    for _, row in sweep_df.iterrows():
                        nc = int(row['n_candidates'])
                        raw_recall = float(row['avg_recall'])
                        recall = raw_recall / 100.0 if raw_recall > 1.0 else raw_recall
                        results[(impl_type, dataset, nc)] = {
                            'recall': recall,
                            'qps': float(row['queries_per_second']),
                        }

            except Exception as e:
                logger.warning(f'Error reading {search_results_csv}: {e}')
    
    if not results:
        logger.error(
            'No sweep results found for index comparison. '
            'Make sure experiments with _10_10000 suffix and n_candidates exist.'
        )
        return

    # Extract unique implementations/datasets/n_candidates (exclude Python from this comparison).
    impl_types = sorted(set(impl_type for impl_type, _, _ in results.keys() if impl_type != 'python'))
    datasets = sorted(set(dataset for _, dataset, _ in results.keys()))
    n_candidates_values = sorted(set(nc for _, _, nc in results.keys()))

    # Organize data by dataset -> implementation -> n_candidates for per-dataset subplots.
    dataset_data: dict[str, dict[str, dict[int, dict[str, float]]]] = {}
    for dataset in datasets:
        dataset_data[dataset] = {}
        for impl_type in impl_types:
            points = {
                nc: results[(impl_type, dataset, nc)]
                for nc in n_candidates_values
                if (impl_type, dataset, nc) in results
            }
            if points:
                dataset_data[dataset][impl_type] = points

    datasets_to_plot = [ds for ds in datasets if ds != '10M' and dataset_data.get(ds)]
    if not datasets_to_plot:
        logger.error('No non-Python dataset data found for index comparison plots')
        return

    if len(datasets_to_plot) < 4:
        logger.warning(f'Expected 4 datasets after excluding 10M, found {len(datasets_to_plot)}')

    # Create a fixed 2x2 grid for the four remaining datasets.
    # Each plot shows Recall (x-axis) vs QPS (y-axis).
    n_rows = 2
    n_cols = 2
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(13, 8.6), squeeze=False)

    # Collect all handles and labels for single legend
    all_handles = []
    all_labels = []

    for plot_idx, dataset in enumerate(datasets_to_plot[:4]):
        row_idx = plot_idx // 2
        col_idx = plot_idx % 2
        ax = axes[row_idx][col_idx]
        present_impls = sorted(dataset_data[dataset].keys())
        print(dataset)
        match dataset:
            case '10M':
                display_dataset_name = 'LAION5B - 10M'
            case '100M':
                display_dataset_name = 'LAION5B - 100M'
            case 'DEEP1B_10M':
                display_dataset_name = 'Deep1B'
            case "VIBE_IMAGENET":
                display_dataset_name = 'imagenet-align-640-normalized'
            case "VIBE_LLAMA":
                display_dataset_name = "llama-128-ip"
            case _:
                raise ValueError(f'Unexpected dataset name: {dataset}')


        for impl_type in present_impls:
            color = index_colors.get(impl_type, '#000000')
            display_name = index_display_names.get(impl_type, impl_type.upper())

            # Collect all recall and QPS values for this implementation across all n_candidates
            recalls = []
            qps_vals = []
            for nc in sorted(dataset_data[dataset][impl_type].keys()):
                recall = dataset_data[dataset][impl_type][nc]['recall']
                qps = dataset_data[dataset][impl_type][nc]['qps']
                if pd.notna(recall) and pd.notna(qps):
                    recalls.append(recall)
                    qps_vals.append(qps)

            if recalls and qps_vals:
                # Sort by recall to draw connecting lines in order
                sorted_pairs = sorted(zip(recalls, qps_vals), key=lambda x: x[0])
                recalls_sorted = [x[0] for x in sorted_pairs]
                qps_sorted = [x[1] for x in sorted_pairs]
                
                # Draw connecting line
                ax.plot(
                    recalls_sorted,
                    qps_sorted,
                    color=color,
                    linewidth=2.0,
                    alpha=0.6,
                )
                
                # Draw scatter points
                scatter = ax.scatter(
                    recalls,
                    qps_vals,
                    marker='o',
                    s=120,
                    color=color,
                    alpha=0.75,
                    label=display_name,
                    edgecolors='black',
                    linewidths=0.8,
                )
                
                # Collect handles and labels for single legend (only once per implementation)
                if display_name not in all_labels:
                    all_handles.append(scatter)
                    all_labels.append(display_name)

        # Configure axes
        ax.set_xlabel('Recall', fontweight='bold', fontsize=12)
        ax.set_ylabel('Queries Per Second (QPS)', fontweight='bold', fontsize=12)
        ax.set_yscale('log')
        ax.set_title(f'{display_dataset_name} - Recall vs QPS Trade-off', fontweight='bold', fontsize=13)
        ax.grid(True, alpha=0.3, linestyle='--', which='both')

    # Hide any unused axes if fewer than four datasets are present.
    for plot_idx in range(len(datasets_to_plot), 4):
        row_idx = plot_idx // 2
        col_idx = plot_idx % 2
        axes[row_idx][col_idx].set_visible(False)

    # Add single legend for the entire figure
    fig.legend(all_handles, all_labels, fontsize=11, framealpha=0.95, loc='upper center', 
               bbox_to_anchor=(0.5, 0.98), ncol=min(3, len(all_labels)))

    fig.suptitle(
        f'Index Comparison: Recall vs QPS Trade-off{title_suffix}',
        fontweight='bold',
        fontsize=14,
        y=0.995,
    )

    plt.tight_layout(rect=[0, 0, 1, 0.985])
    
    # Save figure
    output_path = output_dir / f'{output_stem}.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    logger.info(f'Saved index comparison visualization to {output_path}')
    plt.close()
    
    # Generate statistics
    stats_text = "INDEX COMPARISON ANALYSIS - RECALL VS QPS TRADE-OFF\n"
    stats_text += "=" * 80 + "\n\n"
    stats_text += "CONFIGURATION: Arity=10, Bucket Size=10,000\n"
    stats_text += "X-axis: Recall (0.0-1.0)\n"
    stats_text += "Y-axis: QPS (log scale)\n\n"
    stats_text += "INDEX IMPLEMENTATIONS:\n"
    for impl_type in impl_types:
        display_name = index_display_names.get(impl_type, impl_type.upper())
        stats_text += f"  - {display_name}: {index_colors.get(impl_type, '#000000')}\n"
    stats_text += "\n" + "=" * 80 + "\n\n"

    stats_text += "PLOT LAYOUT:\n"
    stats_text += "  - One large figure with multiple subplots\n"
    stats_text += "  - 2x2 grid of datasets (10M excluded)\n"
    stats_text += "  - Single plot: Recall (x-axis) vs QPS (y-axis, log scale)\n"
    stats_text += "  - Each implementation shown as scatter points\n\n"
    stats_text += "PER-DATASET SWEEP RESULTS:\n"
    stats_text += "-" * 80 + "\n"

    for dataset in datasets_to_plot:
        stats_text += f"\n{dataset}:\n"
        for impl_type in sorted(dataset_data[dataset].keys()):
            display_name = index_display_names.get(impl_type, impl_type.upper())
            stats_text += f"\n  {display_name}:\n"
            stats_text += f"    {'n_candidates':>12} | {'Recall':>10} | {'QPS':>12}\n"
            stats_text += f"    {'-' * 12}-+-{'-' * 10}-+-{'-' * 12}\n"
            for nc in sorted(dataset_data[dataset][impl_type].keys()):
                recall = dataset_data[dataset][impl_type][nc]['recall']
                qps = dataset_data[dataset][impl_type][nc]['qps']
                stats_text += f"    {nc:12d} | {recall:10.6f} | {qps:12.2f}\n"

    stats_text += "\n" + "=" * 80 + "\n"
    stats_text += "REACTION-CURVE SUMMARY:\n"
    stats_text += "-" * 80 + "\n"

    # Compute cross-dataset means for the summary section.
    aggregated: dict[str, dict[int, dict[str, float]]] = {}
    for impl_type in impl_types:
        aggregated[impl_type] = {}
        for nc in n_candidates_values:
            recall_points = [
                results[(impl_type, ds, nc)]['recall']
                for ds in datasets_to_plot
                if (impl_type, ds, nc) in results
            ]
            qps_points = [
                results[(impl_type, ds, nc)]['qps']
                for ds in datasets_to_plot
                if (impl_type, ds, nc) in results
            ]
            if not recall_points or not qps_points:
                continue
            aggregated[impl_type][nc] = {
                'recall': float(np.nanmean(recall_points)),
                'qps': float(np.nanmean(qps_points)),
            }

    for impl_type in impl_types:
        if not aggregated.get(impl_type):
            continue
        display_name = index_display_names.get(impl_type, impl_type.upper())
        nc_sorted = sorted(aggregated[impl_type].keys())
        first_nc = nc_sorted[0]
        last_nc = nc_sorted[-1]
        qps_first = aggregated[impl_type][first_nc]['qps']
        qps_last = aggregated[impl_type][last_nc]['qps']
        recall_first = aggregated[impl_type][first_nc]['recall']
        recall_last = aggregated[impl_type][last_nc]['recall']

        qps_decay_ratio = (qps_last / qps_first) if qps_first else np.nan
        recall_gain = recall_last - recall_first

        stats_text += f"\n{display_name}:\n"
        stats_text += f"  QPS decay ({first_nc}->{last_nc}): {qps_first:.2f} -> {qps_last:.2f} ({qps_decay_ratio:.4f}x)\n"
        stats_text += f"  Recall gain ({first_nc}->{last_nc}): {recall_first:.6f} -> {recall_last:.6f} (+{recall_gain:.6f})\n"

    # Add comparison summary using global averages over the sweep.
    stats_text += "\n" + "=" * 80 + "\n"
    stats_text += "BEST AVERAGE PERFORMANCE ACROSS SWEEP:\n"
    stats_text += "-" * 80 + "\n"

    best_recall_impl = max(
        impl_types,
        key=lambda i: np.nanmean([aggregated[i][nc]['recall'] for nc in aggregated.get(i, {})])
        if aggregated.get(i) else -np.inf,
    )
    best_qps_impl = max(
        impl_types,
        key=lambda i: np.nanmean([aggregated[i][nc]['qps'] for nc in aggregated.get(i, {})])
        if aggregated.get(i) else -np.inf,
    )

    best_recall_name = index_display_names.get(best_recall_impl, best_recall_impl.upper())
    best_qps_name = index_display_names.get(best_qps_impl, best_qps_impl.upper())

    stats_text += f"\nBest Average Recall:  {best_recall_name}\n"
    stats_text += f"Best Average QPS:     {best_qps_name}\n"
    
    stats_file = output_dir / f'{stats_stem}.txt'
    with open(stats_file, 'w') as f:
        f.write(stats_text)


def visualize_index_comparison_llama(experiment_dir: Path) -> None:
    """Visualize the index comparison sweep for the llama dataset only."""
    visualize_index_comparison(
        experiment_dir,
        allowed_impl_types={'ivflat', 'lmi', 'rust', 'rust-bulk'},
        allowed_datasets={'VIBE_LLAMA'},
        output_stem='index_comparison_llama',
        stats_stem='index_comparison_llama_statistics',
        title_suffix=' - llama only',
    )



def visualize_recall_variance(experiment_dir: Path) -> None:
    """
    Create publication-quality visualizations for recall variance experiment.
    
    Compares Python and Rust implementations loaded with the same model weights
    across multiple runs (different arity and bucket_size combinations) to demonstrate implementation parity.
    
    Visualization: Parity Scatter Plot
    - X-axis: Python recall
    - Y-axis: Rust recall
    - Diagonal line indicates perfect match
    - Points clustered on diagonal = high parity
    - Each color represents a parameter configuration (arity, bucket_size)
    """
    recall_variance_dir = experiment_dir / 'recall_variance'
    output_dir = experiment_dir / 'visualization'
    output_dir.mkdir(exist_ok=True)
    
    python_load_csv = recall_variance_dir / 'python_load' / 'search_results.csv'
    rust_load_csv = recall_variance_dir / 'rust_load' / 'search_results.csv'
    params_csv = recall_variance_dir / 'params.csv'
    
    python_df = pd.read_csv(python_load_csv)
    rust_df = pd.read_csv(rust_load_csv)
    
    python_recalls = python_df['avg_recall'].values
    rust_recalls = rust_df['avg_recall'].values
    
    # Ensure both arrays have the same length (use minimum)
    min_len = min(len(python_recalls), len(rust_recalls))
    python_recalls = python_recalls[:min_len]
    rust_recalls = rust_recalls[:min_len]
    
    # Load parameters if available
    params = None
    if params_csv.exists():
        params = pd.read_csv(params_csv)
    
    # Create figure with single plot
    fig, ax1 = plt.subplots(figsize=(10, 8))
    
    # --- Parity Scatter Plot with parameter coloring ---
    if params is not None and len(params) > 0:
        # Create color map for parameter combinations
        unique_configs = params[['arity', 'bucket_size']].drop_duplicates()
        n_configs = len(unique_configs)
        cmap = plt.cm.get_cmap('tab20' if n_configs <= 20 else 'hsv')
        color_map = {}
        
        for idx, (_, row) in enumerate(unique_configs.iterrows()):
            config_key = (int(row['arity']), int(row['bucket_size']))
            color_map[config_key] = cmap(idx / max(n_configs - 1, 1))
        
        # Plot points colored by parameter configuration
        for idx in range(min(len(python_recalls), len(params))):
            arity = int(params.iloc[idx]['arity'])
            bucket_size = int(params.iloc[idx]['bucket_size'])
            config_key = (arity, bucket_size)
            color = color_map.get(config_key, '#000000')
            
            ax1.scatter(python_recalls[idx], rust_recalls[idx], 
                       color=color, s=120, alpha=0.7, edgecolors='black', linewidth=0.6, zorder=2)
        
        # Create legend from color map
        from matplotlib.lines import Line2D
        legend_elements = []
        for config_key in sorted(color_map.keys()):
            arity, bucket_size = config_key
            color = color_map[config_key]
            legend_elements.append(Line2D([0], [0], marker='o', color='w', 
                                         markerfacecolor=color, markersize=10, 
                                         markeredgecolor='black', markeredgewidth=0.6,
                                         label=f'Arity={arity}, BS={bucket_size}'))
        
        ax1.legend(handles=legend_elements, fontsize=9, framealpha=0.95, loc='upper left')
    else:
        # Fallback: single color if no params available
        ax1.scatter(python_recalls, rust_recalls, c=SCATTER_COLOR, s=120, alpha=0.7, 
                   edgecolors=SCATTER_EDGE_COLOR, linewidth=0.6, zorder=2)
    
    # Add diagonal line (perfect parity reference)
    min_recall = min(python_recalls.min(), rust_recalls.min())
    max_recall = max(python_recalls.max(), rust_recalls.max())
    margin = (max_recall - min_recall) * 0.05
    
    ax1.plot([min_recall - margin, max_recall + margin], 
            [min_recall - margin, max_recall + margin], 
            DIAGONAL_LINE_COLOR + DIAGONAL_LINE_STYLE, alpha=0.5, linewidth=DIAGONAL_LINE_WIDTH, label='Perfect Parity (y=x)', zorder=1)
    
    ax1.set_xlabel('Python Recall', fontweight='bold', fontsize=12)
    ax1.set_ylabel('Rust Recall', fontweight='bold', fontsize=12)
    ax1.set_title('Implementation Parity: Python vs. Rust Recall', 
                 fontweight='bold', fontsize=13)
    ax1.grid(True, alpha=0.3, linestyle='--', zorder=0)
    ax1.set_xlim(min_recall - margin, max_recall + margin)
    ax1.set_ylim(min_recall - margin, max_recall + margin)
    
    plt.tight_layout()
    
    # Save figure
    output_path = output_dir / 'recall_variance_parity.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    logger.info(f'Saved recall variance visualization to {output_path}')
    plt.close()
    
    # --- Generate Statistics Table ---
    stats_text = f"""RECALL VARIANCE - PARITY ANALYSIS
{'='*70}

Experiment: Recall variance across multiple configurations (different arity and bucket_size)
Dataset: 300K vectors
Methodology: Python index built and exported. Rust index loaded with same weights.

Python Implementation (Loaded Weights):
  - Mean Recall:     {python_recalls.mean():.6f}
  - Std Dev Recall:  {python_recalls.std():.6f}
  - Min Recall:      {python_recalls.min():.6f}
  - Max Recall:      {python_recalls.max():.6f}

Rust Implementation (Loaded Weights):
  - Mean Recall:     {rust_recalls.mean():.6f}
  - Std Dev Recall:  {rust_recalls.std():.6f}
  - Min Recall:      {rust_recalls.min():.6f}
  - Max Recall:      {rust_recalls.max():.6f}

"""
    
    if params is not None:
        stats_text += "PARAMETER CONFIGURATIONS:\n"
        stats_text += "-" * 70 + "\n"
        for idx in range(min(len(params), len(python_recalls))):
            arity = int(params.iloc[idx]['arity'])
            bucket_size = int(params.iloc[idx]['bucket_size'])
            py_recall = python_recalls[idx]
            rust_recall = rust_recalls[idx]
            parity_diff = abs(py_recall - rust_recall)
            stats_text += f"Arity={arity:2d}, Bucket Size={bucket_size:5d}: "
            stats_text += f"Python={py_recall:.6f}, Rust={rust_recall:.6f}, Diff={parity_diff:.6f}\n"
    
    stats_file = output_dir / 'recall_variance_statistics.txt'
    with open(stats_file, 'w') as f:
        f.write(stats_text)



def visualize_pareto_frontier(experiment_dir: Path) -> None:
    """
    Visualize Global Pareto Frontier across all datasets.
    
    Generates individual plots for each dataset, demonstrating the superior 
    speed-vs-quality trade-offs of Rust across various configuration parameters.
    
    Visualization uses:
    - Marker shapes for Bucket Sizes: ● (circles)=1K, ■ (squares)=5K, ▲ (triangles)=10K
    - Line styles for Arity: — (solid)=3, - - (dashed)=5, · · · (dotted)=10
    """
    pareto_root = experiment_dir / 'pareto_frontier'
    
    # Find all datasets in pareto_frontier directory
    datasets_to_plot = []
    for dataset_dir in sorted(pareto_root.glob('*')):
        if dataset_dir.is_dir():
            datasets_to_plot.append(dataset_dir.name)
    
    if not datasets_to_plot:
        logger.warning(f'No datasets found in {pareto_root}')
        return
    
    # Process each dataset
    output_dir = experiment_dir / 'visualization'
    output_dir.mkdir(exist_ok=True)
    for dataset in datasets_to_plot:
        _visualize_pareto_frontier_for_dataset(experiment_dir, dataset, output_dir)


def _visualize_pareto_frontier_for_dataset(experiment_dir: Path, dataset: str, output_dir: Path) -> None:
    """Generate pareto frontier plot for a specific dataset."""
    pareto_dir = experiment_dir / 'pareto_frontier' / dataset
    
    # Marker mapping uses full configuration (arity + bucket size).
    marker_by_config = {
        (2, 1000): ('o', 'Bucket Size=1000, Arity=2'),
        (3, 5000): ('s', 'Bucket Size=5000, Arity=3'),
        (10, 10000): ('^', 'Bucket Size=10000, Arity=10'),
    }
    
    # Collect results from all config combinations
    implementations = {}
    config_metadata = {}  # Store arity and bucket_size for each implementation
    
    for config_dir in sorted(pareto_dir.glob('*')):
        if not config_dir.is_dir() or config_dir == output_dir:
            continue
        
        search_results_csv = config_dir / 'search_results.csv'
        if not search_results_csv.exists():
            logger.warning(f'Missing {search_results_csv}')
            continue
        
        df = pd.read_csv(search_results_csv)
        impl_name = config_dir.name
        implementations[impl_name] = df
        
        # Parse arity and bucket_size from directory name (e.g., "rust_2_10" or "python_4_20")
        parts = impl_name.split('_')
        if len(parts) >= 3:
            try:
                impl_type = parts[0]
                # Only include python or rust implementations
                if impl_type not in ['python', 'rust']:
                    continue
                arity = int(parts[1])
                bucket_size = int(parts[2])
                config_metadata[impl_name] = {
                    'impl_type': impl_type,
                    'arity': arity,
                    'bucket_size': bucket_size,
                }
            except (ValueError, IndexError):
                logger.warning(f'Could not parse config from {impl_name}')
        else:
            logger.warning(f'Invalid config name format: {impl_name}')
    
    # Create figure
    fig, ax = plt.subplots(figsize=(14, 8))
    
    color_map = IMPL_COLORS.copy()
    
    stats_by_impl = {}
    
    # First pass: plot scatter points and collect data by config
    config_data = {}  # Store data grouped by config
    
    for impl_name, df in implementations.items():
        if impl_name not in config_metadata:
            continue
        
        metadata = config_metadata[impl_name]
        impl_type = metadata['impl_type']
        arity = metadata['arity']
        bucket_size = metadata['bucket_size']
        
        recalls = df['avg_recall'].values
        qps = df['queries_per_second'].values
        
        config_key = (impl_type, arity, bucket_size)
        if config_key not in config_data:
            config_data[config_key] = {'recalls': [], 'qps': []}
        config_data[config_key]['recalls'].extend(recalls)
        config_data[config_key]['qps'].extend(qps)
        
        # Store stats
        stats_by_impl[impl_name] = {
            'mean_recall': recalls.mean(),
            'max_recall': recalls.max(),
            'min_recall': recalls.min(),
            'mean_qps': qps.mean(),
            'max_qps': qps.max(),
            'min_qps': qps.min(),
        }
    
    # Second pass: plot points and lines grouped by config
    for (impl_type, arity, bucket_size), data in sorted(config_data.items()):
        recalls = np.array(data['recalls'])
        qps = np.array(data['qps'])
        
        # Use marker encoding by full (arity, bucket_size) configuration.
        marker = marker_by_config.get((arity, bucket_size), ('o', 'Other configuration'))[0]
        color = color_map.get(impl_type, '#000000')
        
        # Sort by recall for proper line drawing
        sort_idx = np.argsort(recalls)
        recalls_sorted = recalls[sort_idx]
        qps_sorted = qps[sort_idx]
        
        # Plot scatter points
        label_key = f"{impl_type.upper()}_BS{bucket_size}"
        ax.scatter(recalls_sorted, qps_sorted, s=200, alpha=0.8, edgecolors='black', 
                  linewidth=1.2, label=label_key, color=color, marker=marker, zorder=3)
        
        # Draw connecting lines
        if len(recalls_sorted) > 1:
            ax.plot(recalls_sorted, qps_sorted, linestyle='-', color=color,
                   linewidth=2, alpha=0.7, zorder=2)
    
    # Create custom legend
    ax.set_xlabel('Recall', fontweight='bold', fontsize=12)
    ax.set_ylabel('Queries Per Second (QPS)', fontweight='bold', fontsize=12)
    ax.set_yscale('log')
    ax.set_title(f'Global Pareto Frontier - Quality vs. Throughput ({dataset})', 
                 fontweight='bold', fontsize=14)
    ax.grid(True, alpha=0.3, linestyle='--', which='both')
    
    # Build custom legend from scatter points for markers
    from matplotlib.lines import Line2D
    legend_elements = []
    
    # Add implementation color legend
    legend_elements.append(Line2D([0], [0], marker='o', color='w', label='Implementations',
                                 markerfacecolor='white', markersize=0))
    legend_elements.append(Line2D([0], [0], marker='o', color='w', markerfacecolor=IMPL_COLORS['python'],
                                 markersize=10, label='Python'))
    legend_elements.append(Line2D([0], [0], marker='o', color='w', markerfacecolor=IMPL_COLORS['rust'],
                                 markersize=10, label='Rust'))
    
    legend_elements.append(Line2D([0], [0], color='w', label=''))  # Spacer
    
    # Add full-configuration marker legend
    legend_elements.append(Line2D([0], [0], marker='o', color='w', label='Marker Configurations',
                                 markerfacecolor='white', markersize=0))
    legend_elements.append(Line2D([0], [0], marker='o', color='w', markerfacecolor='gray',
                                 markersize=10, label='Bucket Size=1000, Arity=2'))
    legend_elements.append(Line2D([0], [0], marker='s', color='w', markerfacecolor='gray',
                                 markersize=10, label='Bucket Size=5000, Arity=3'))
    legend_elements.append(Line2D([0], [0], marker='^', color='w', markerfacecolor='gray',
                                 markersize=10, label='Bucket Size=10000, Arity=10'))
    
    ax.legend(handles=legend_elements, loc='best', fontsize=10, framealpha=0.95)
    
    plt.tight_layout()
    output_path = output_dir / f'pareto_frontier_{dataset}.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    logger.info(f'Saved pareto frontier visualization to {output_path}')
    plt.close()
    
    # Write statistics
    stats_text = f"PARETO FRONTIER ANALYSIS - {dataset} SCALE\n"
    stats_text += "=" * 70 + "\n\n"
    stats_text += "VISUALIZATION KEY:\n"
    stats_text += "  Lines: Solid for all curves\n"
    stats_text += "  Markers (full configuration): ○ Bucket Size=1000, Arity=2 | □ Bucket Size=5000, Arity=3 | △ Bucket Size=10000, Arity=10\n"
    stats_text += "\n" + "=" * 70 + "\n\n"
    
    for impl_name, stats in sorted(stats_by_impl.items()):
        stats_text += f"{impl_name}:\n"
        stats_text += f"  Recall:  Mean={stats['mean_recall']:.6f}, Min={stats['min_recall']:.6f}, Max={stats['max_recall']:.6f}\n"
        stats_text += f"  QPS:     Mean={stats['mean_qps']:.1f}, Min={stats['min_qps']:.1f}, Max={stats['max_qps']:.1f}\n\n"
    
    stats_file = output_dir / f'pareto_frontier_{dataset}_statistics.txt'
    with open(stats_file, 'w') as f:
        f.write(stats_text)



def visualize_build_time(experiment_dir: Path) -> None:
    """
    Visualize build time with two separate plots:
    1. Python vs Rust (Dynamic Learned Index) on 10M dataset
    2. Rust vs IVFFlat vs LMI on 10M dataset
    
    Uses grouped bar charts with representative configurations (light to heavy).
    """
    output_dir = experiment_dir / 'visualization'
    output_dir.mkdir(exist_ok=True)
    
    # Plot 1: Python vs Rust comparison on 10M
    _visualize_build_time_python_vs_rust(experiment_dir, output_dir)
    
    # Plot 2: Rust vs baselines (IVFFlat, LMI) on 10M
    _visualize_build_time_rust_vs_baselines(experiment_dir, output_dir)


def _load_build_time_for_config(config_dir: Path) -> float | None:
    """
    Load build time from a configuration directory.
    Returns the total_time from the last row of build_insert_df.csv, or None if not found.
    """
    build_csv = config_dir / 'build_insert_df.csv'
    if not build_csv.exists():
        return None
    
    try:
        df = pd.read_csv(build_csv)
        if df.empty or 'total_time' not in df.columns:
            return None
        return float(df['total_time'].iloc[-1])
    except Exception as e:
        logger.warning(f'Error reading {build_csv}: {e}')
        return None


def _select_representative_configs(
    configs: list[tuple[int, int]]  # List of (arity, bucket_size) tuples
) -> list[tuple[int, int]]:
    """
    Select 3-5 representative configurations from light to heavy.
    
    Sorts by combined "weight" (arity * bucket_size) and picks stratified representatives.
    """
    if len(configs) <= 5:
        return sorted(configs, key=lambda x: x[0] * x[1])
    
    # Sort by weight (arity * bucket_size)
    sorted_configs = sorted(configs, key=lambda x: x[0] * x[1])
    
    # Pick 5 representatives: min, 1/4, 1/2, 3/4, max
    indices = [0, len(sorted_configs)//4, len(sorted_configs)//2, 3*len(sorted_configs)//4, -1]
    selected = []
    for idx in indices:
        if sorted_configs[idx] not in selected:
            selected.append(sorted_configs[idx])
    
    return sorted(selected, key=lambda x: x[0] * x[1])


def _visualize_build_time_python_vs_rust(experiment_dir: Path, output_dir: Path) -> None:
    """
    Create grouped bar chart comparing Python and Rust build times on 10M dataset.
    
    X-axis: Representative configurations (3-5 tuples from light to heavy)
    Y-axis: Build time in seconds
    Bars: Python (blue) and Rust (orange) side-by-side
    """
    pareto_dir = experiment_dir / 'pareto_frontier' / '10M'
    
    if not pareto_dir.exists():
        logger.warning(f'10M dataset not found at {pareto_dir}')
        return
    
    # Color scheme
    color_map = IMPL_COLORS.copy()
    
    # Collect build times
    build_times = {}  # key: (impl_type, arity, bucket_size), value: build_time
    
    for config_dir in sorted(pareto_dir.glob('*')):
        if not config_dir.is_dir():
            continue
        
        impl_name = config_dir.name
        parts = impl_name.split('_')
        
        if len(parts) < 3:
            continue
        
        try:
            impl_type = parts[0]
            if impl_type not in ['python', 'rust']:
                continue
            
            arity = int(parts[1])
            bucket_size = int(parts[2])
            
            build_time = _load_build_time_for_config(config_dir)
            if build_time is not None:
                build_times[(impl_type, arity, bucket_size)] = build_time
        except (ValueError, IndexError) as e:
            logger.warning(f'Could not parse config from {impl_name}: {e}')
    
    if not build_times:
        logger.error('No build time data found for Python vs Rust comparison')
        return
    
    # Extract unique configurations
    configs = sorted(set((arity, bucket_size) for _, arity, bucket_size in build_times.keys()))
    
    # Select representative configs (3-5 from light to heavy)
    representative_configs = _select_representative_configs(configs)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(14, 7))
    
    # Setup bar positions
    bar_width = 0.35
    group_spacing = 1.2
    x_positions = []
    x_labels = []
    
    for group_idx, (arity, bucket_size) in enumerate(representative_configs):
        group_x = group_idx * group_spacing
        
        # Python bar (left)
        python_time = build_times.get(('python', arity, bucket_size))
        if python_time is not None:
            python_x = group_x - bar_width / 2
            ax.bar(python_x, python_time, width=bar_width, color=color_map['python'],
                  edgecolor='black', linewidth=1.2, alpha=0.85, label='Python' if group_idx == 0 else '')
        
        # Rust bar (right)
        rust_time = build_times.get(('rust', arity, bucket_size))
        if rust_time is not None:
            rust_x = group_x + bar_width / 2
            ax.bar(rust_x, rust_time, width=bar_width, color=color_map['rust'],
                  edgecolor='black', linewidth=1.2, alpha=0.85, label='Rust' if group_idx == 0 else '')
        
        # Group label
        x_positions.append(group_x)
        x_labels.append(f'A={arity}\nBS={bucket_size//1000}K')
    
    # Customize plot
    ax.set_xlabel('Configuration (Arity, Bucket Size)', fontweight='bold', fontsize=12)
    ax.set_ylabel('Build Time (seconds)', fontweight='bold', fontsize=12)
    ax.set_title('Build Scalability: Python vs. Rust\n10M Dataset',
                 fontweight='bold', fontsize=14)
    ax.set_xticks(x_positions)
    ax.set_xticklabels(x_labels, fontsize=11)
    ax.grid(True, alpha=0.3, axis='y', linestyle='--')
    ax.legend(fontsize=11, framealpha=0.95, loc='upper left')
    
    plt.tight_layout()
    
    # Save figure
    output_path = output_dir / 'build_time_python_vs_rust.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    logger.info(f'Saved Python vs Rust build time visualization to {output_path}')
    plt.close()
    
    # Generate statistics
    stats_text = "BUILD TIME ANALYSIS: PYTHON vs. DYNAMIC LEARNED INDEX (RUST)\n"
    stats_text += "=" * 75 + "\n\n"
    stats_text += "DATASET: 10M vectors\n"
    stats_text += "METRIC: Total build time (index construction + insertion) in seconds\n\n"
    stats_text += "VISUALIZATION:\n"
    stats_text += "  - Grouped bar chart with side-by-side Python and Rust bars\n"
    stats_text += "  - X-axis: Representative configurations (Arity, Bucket Size) from light to heavy\n"
    stats_text += "  - Y-axis: Build time in seconds\n\n"
    stats_text += "=" * 75 + "\n"
    stats_text += "BUILD TIME RESULTS:\n"
    stats_text += "-" * 75 + "\n\n"
    
    for arity, bucket_size in representative_configs:
        stats_text += f"Configuration: Arity={arity}, Bucket Size={bucket_size}\n"
        python_time = build_times.get(('python', arity, bucket_size))
        rust_time = build_times.get(('rust', arity, bucket_size))
        
        if python_time is not None:
            stats_text += f"  Python (Loaded):              {python_time:8.2f}s\n"
        if rust_time is not None:
            stats_text += f"  Dynamic Learned Index (Rust): {rust_time:8.2f}s\n"
        
        if python_time is not None and rust_time is not None:
            speedup = python_time / rust_time
            stats_text += f"  Speedup (Python/Rust):        {speedup:8.2f}x\n"
        stats_text += "\n"
    
    # Summary statistics
    stats_text += "=" * 75 + "\n"
    stats_text += "SUMMARY STATISTICS:\n"
    stats_text += "-" * 75 + "\n\n"
    
    python_times = [bt for (it, _, _), bt in build_times.items() if it == 'python']
    rust_times = [bt for (it, _, _), bt in build_times.items() if it == 'rust']
    
    if python_times:
        stats_text += "PYTHON:\n"
        stats_text += f"  Mean Build Time:  {np.mean(python_times):.2f}s\n"
        stats_text += f"  Min Build Time:   {np.min(python_times):.2f}s\n"
        stats_text += f"  Max Build Time:   {np.max(python_times):.2f}s\n\n"
    
    if rust_times:
        stats_text += "DYNAMIC LEARNED INDEX (RUST):\n"
        stats_text += f"  Mean Build Time:  {np.mean(rust_times):.2f}s\n"
        stats_text += f"  Min Build Time:   {np.min(rust_times):.2f}s\n"
        stats_text += f"  Max Build Time:   {np.max(rust_times):.2f}s\n\n"
    
    if python_times and rust_times:
        overall_speedup = np.mean(python_times) / np.mean(rust_times)
        stats_text += f"OVERALL SPEEDUP (Python/Rust):  {overall_speedup:.2f}x\n"
    
    stats_file = output_dir / 'build_time_python_vs_rust_statistics.txt'
    with open(stats_file, 'w') as f:
        f.write(stats_text)



def _visualize_build_time_rust_vs_baselines(experiment_dir: Path, output_dir: Path) -> None:
    """
    Create grouped bar chart comparing Rust, IVFFlat, and LMI build times across all datasets.
    
    X-axis: Dataset names (grouped)
    Y-axis: Build time in seconds
    Bars: Rust (orange), IVFFlat (purple), LMI (green) side-by-side within each dataset
    
    For each dataset, aggregates build times across all configurations.
    """
    pareto_root = experiment_dir / 'pareto_frontier'
    
    if not pareto_root.exists():
        logger.warning(f'pareto_frontier directory not found at {pareto_root}')
        return
    
    # Color scheme
    color_map = INDEX_COLORS.copy()
    
    # Collect build times by dataset and implementation
    # Key: (dataset, impl_type), Value: list of build times
    dataset_build_times: dict[tuple[str, str], list[float]] = {}
    
    # Find all datasets
    datasets = []
    for dataset_dir in sorted(pareto_root.glob('*')):
        if dataset_dir.is_dir() and dataset_dir.name != '100M':
            datasets.append(dataset_dir.name)
    
    if not datasets:
        logger.error('No datasets found in pareto_frontier')
        return
    
    # Collect build times for each dataset and implementation
    for dataset in datasets:
        dataset_dir = pareto_root / dataset
        
        for config_dir in sorted(dataset_dir.glob('*')):
            if not config_dir.is_dir():
                continue
            
            impl_name = config_dir.name
            parts = impl_name.split('_')
            
            if len(parts) < 3:
                continue
            
            try:
                impl_type = parts[0]
                if impl_type not in ['rust', 'ivflat', 'lmi']:
                    continue
                
                build_time = _load_build_time_for_config(config_dir)
                if build_time is not None:
                    key = (dataset, impl_type)
                    if key not in dataset_build_times:
                        dataset_build_times[key] = []
                    dataset_build_times[key].append(build_time)
            except (ValueError, IndexError) as e:
                logger.warning(f'Could not parse config from {impl_name}: {e}')
    
    if not dataset_build_times:
        logger.error('No build time data found for Rust vs Baselines comparison')
        return
    
    # Determine which implementations are available
    impl_types = sorted(set(impl_type for _, impl_type in dataset_build_times.keys()))
    
    # Compute mean build time for each (dataset, impl_type) pair
    aggregated_times = {}  # Key: (dataset, impl_type), Value: mean build time
    for (dataset, impl_type), times in dataset_build_times.items():
        aggregated_times[(dataset, impl_type)] = np.mean(times)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(14, 7))
    
    # Setup bar positions
    num_impls = len(impl_types)
    bar_width = 0.25
    group_spacing = 1.2
    x_positions = []
    x_labels = []
    
    for group_idx, dataset in enumerate(datasets):
        group_x = group_idx * group_spacing
        
        for impl_idx, impl_type in enumerate(impl_types):
            impl_time = aggregated_times.get((dataset, impl_type))
            if impl_time is not None:
                # Calculate position (center the bars around group_x)
                offset = (impl_idx - num_impls / 2 + 0.5) * bar_width
                bar_x = group_x + offset
                
                if impl_type == 'rust':
                    display_label = 'Dynamic Learned Index (Rust)' if group_idx == 0 else ''
                else:
                    display_label = impl_type.upper() if group_idx == 0 else ''
                
                ax.bar(bar_x, impl_time, width=bar_width, color=color_map.get(impl_type, '#000000'),
                      edgecolor='black', linewidth=1.2, alpha=0.85, label=display_label)
        
        # Group label
        x_positions.append(group_x)
        x_labels.append(dataset)
    
    # Customize plot
    ax.set_xlabel('Dataset', fontweight='bold', fontsize=12)
    ax.set_ylabel('Build Time (seconds)', fontweight='bold', fontsize=12)
    ax.set_title('Build Time Across Datasets: Dynamic Learned Index vs. Baselines\n(Aggregated across all configurations)',
                 fontweight='bold', fontsize=14)
    ax.set_xticks(x_positions)
    ax.set_xticklabels(x_labels, fontsize=11)
    ax.grid(True, alpha=0.3, axis='y', linestyle='--')
    ax.legend(fontsize=11, framealpha=0.95, loc='upper left')
    
    plt.tight_layout()
    
    # Save figure
    output_path = output_dir / 'build_time_rust_vs_baselines.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    logger.info(f'Saved Rust vs Baselines build time visualization to {output_path}')
    plt.close()
    
    # Generate statistics
    stats_text = "BUILD TIME ANALYSIS: DYNAMIC LEARNED INDEX (RUST) vs. BASELINES\n"
    stats_text += "=" * 75 + "\n\n"
    stats_text += "DATASETS: All available datasets\n"
    stats_text += "METRIC: Mean total build time (index construction + insertion) in seconds\n"
    stats_text += "IMPLEMENTATIONS: Dynamic Learned Index (Rust), IVFFlat, LMI\n"
    stats_text += "AGGREGATION: Mean across all configurations for each dataset\n\n"
    stats_text += "VISUALIZATION:\n"
    stats_text += "  - Grouped bar chart with side-by-side implementation bars\n"
    stats_text += "  - X-axis: Dataset names\n"
    stats_text += "  - Y-axis: Build time in seconds\n\n"
    stats_text += "=" * 75 + "\n"
    stats_text += "BUILD TIME RESULTS (AGGREGATED BY DATASET):\n"
    stats_text += "-" * 75 + "\n\n"
    
    for dataset in datasets:
        stats_text += f"Dataset: {dataset}\n"
        dataset_has_data = False
        for impl_type in impl_types:
            impl_time = aggregated_times.get((dataset, impl_type))
            if impl_time is not None:
                display_name = 'Dynamic Learned Index (Rust)' if impl_type == 'rust' else impl_type.upper()
                stats_text += f"  {display_name:30s}: {impl_time:8.2f}s\n"
                dataset_has_data = True
        
        if dataset_has_data:
            # Show speedup for this dataset
            rust_time = aggregated_times.get((dataset, 'rust'))
            ivflat_time = aggregated_times.get((dataset, 'ivflat'))
            lmi_time = aggregated_times.get((dataset, 'lmi'))
            
            if rust_time is not None and ivflat_time is not None:
                speedup = ivflat_time / rust_time
                stats_text += f"  Speedup (IVFFlat/Rust):     {speedup:8.2f}x\n"
            if rust_time is not None and lmi_time is not None:
                ratio = lmi_time / rust_time
                stats_text += f"  Ratio (LMI/Rust):           {ratio:8.2f}x\n"
        
        stats_text += "\n"
    
    # Summary statistics
    stats_text += "=" * 75 + "\n"
    stats_text += "SUMMARY STATISTICS (ACROSS ALL DATASETS):\n"
    stats_text += "-" * 75 + "\n\n"
    
    for impl_type in impl_types:
        times = [bt for (_, it), bt in aggregated_times.items() if it == impl_type]
        if times:
            display_name = 'DYNAMIC LEARNED INDEX (RUST)' if impl_type == 'rust' else impl_type.upper()
            stats_text += f"{display_name}:\n"
            stats_text += f"  Mean Build Time (across datasets):  {np.mean(times):.2f}s\n"
            stats_text += f"  Min Build Time:                     {np.min(times):.2f}s\n"
            stats_text += f"  Max Build Time:                     {np.max(times):.2f}s\n\n"
    
    stats_file = output_dir / 'build_time_rust_vs_baselines_statistics.txt'
    with open(stats_file, 'w') as f:
        f.write(stats_text)



def visualize_build_time_dynamic_python_x_rust(experiment_dir: Path) -> None:
    """
    Create a degradation matrix (timeline heatmap) comparing Python and Rust insertion times.
    
    Visualization: Horizontal grid (heatmap)
    - Rows (Y-axis): Implementations (Python, Rust)
    - Columns (X-axis): Sequential batches (1-20)
    - Color intensity: Insertion time (cool-to-hot color scale)
    
    Matches Python and Rust dynamic experiments by configuration name.
    """
    dynamic_root = experiment_dir / 'dynamic'
    output_dir = experiment_dir / 'visualization'
    output_dir.mkdir(exist_ok=True)
    
    if not dynamic_root.exists():
        logger.warning(f'dynamic directory not found at {dynamic_root}')
        return
    
    python_dir = dynamic_root / 'python'
    rust_dir = dynamic_root / 'rust'
    
    if not python_dir.exists() or not rust_dir.exists():
        logger.warning('Python or Rust dynamic directories not found')
        return
    
    # Find all Python experiment folders
    python_experiments = {}
    for exp_dir in sorted(python_dir.glob('*')):
        if exp_dir.is_dir():
            build_csv = exp_dir / 'build_insert_df.csv'
            if build_csv.exists():
                python_experiments[exp_dir.name] = build_csv
    
    # Find all Rust experiment folders
    rust_experiments = {}
    for exp_dir in sorted(rust_dir.glob('*')):
        if exp_dir.is_dir():
            build_csv = exp_dir / 'build_insert_df.csv'
            if build_csv.exists():
                # Skip clustered variants for now
                if '_clustered' not in exp_dir.name:
                    rust_experiments[exp_dir.name] = build_csv
    
    # Find matching pairs (same configuration name)
    matching_pairs = {}
    for config_name in python_experiments.keys():
        if config_name in rust_experiments:
            matching_pairs[config_name] = {
                'python': python_experiments[config_name],
                'rust': rust_experiments[config_name]
            }
    
    if not matching_pairs:
        logger.warning('No matching Python-Rust experiment pairs found')
        return
    
    # Process each matching pair
    for config_name, paths in sorted(matching_pairs.items()):
        _create_build_time_degradation_heatmap(config_name, paths['python'], paths['rust'], output_dir)


def _create_build_time_degradation_heatmap(config_name: str, python_csv: Path, rust_csv: Path, output_dir: Path) -> None:
    """
    Create a degradation matrix heatmap for a specific Python-Rust configuration pair.
    
    Loads insertion times from build_insert_df.csv and creates a 2D heatmap
    with batches on x-axis and implementations on y-axis.
    """
    try:
        # Load data
        python_df = pd.read_csv(python_csv)
        rust_df = pd.read_csv(rust_csv)
        
        # Extract insertion times (total_time column)
        python_times = python_df['total_time'].values
        rust_times = rust_df['total_time'].values
        
        # Ensure same length (use minimum)
        min_len = min(len(python_times), len(rust_times))
        python_times = python_times[:min_len]
        rust_times = rust_times[:min_len]
        
        # Stack into a matrix: rows = [Python, Rust], columns = batches
        matrix = np.array([python_times, rust_times])
        n_batches = matrix.shape[1]
        
        # Create figure
        fig, ax = plt.subplots(figsize=(16, 6))
        
        # Create heatmap with cool-to-hot colormap
        im = ax.imshow(matrix, cmap='coolwarm', aspect='auto', interpolation='nearest')
        
        # Set axis labels
        ax.set_ylabel('Implementation', fontweight='bold', fontsize=12)
        ax.set_xlabel('Batch Number', fontweight='bold', fontsize=12)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(['Python', 'Rust'], fontsize=11)
        
        # Set x-axis ticks to show batch numbers
        batch_ticks = list(range(0, n_batches, max(1, n_batches // 10)))
        if n_batches - 1 not in batch_ticks:
            batch_ticks.append(n_batches - 1)
        ax.set_xticks(batch_ticks)
        ax.set_xticklabels([str(i + 1) for i in batch_ticks], fontsize=10)
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Insertion Time (seconds)', fontweight='bold', fontsize=11)
        
        # Title
        ax.set_title(f'Build Time Degradation Matrix\nInsertion Time per Batch (Cool→Hot)',
                    fontweight='bold', fontsize=14)
        
        # Add grid for clarity
        ax.set_xticks(np.arange(n_batches) - 0.5, minor=True)
        ax.set_yticks(np.arange(2) - 0.5, minor=True)
        ax.grid(which='minor', color='white', linestyle='-', linewidth=0.5)

        # Annotate each cell so the exact time is visible directly in the heatmap.
        for row_idx, row_values in enumerate(matrix):
            for col_idx, value in enumerate(row_values):
                rgba = im.cmap(im.norm(value))
                luminance = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                text_color = 'white' if luminance < 0.55 else 'black'
                box_facecolor = (0.05, 0.07, 0.10, 0.40) if text_color == 'white' else (1, 1, 1, 0.30)
                box_edgecolor = (1, 1, 1, 0.16) if text_color == 'white' else (0, 0, 0, 0.10)
                ax.text(
                    col_idx,
                    row_idx,
                    f'{value:.1f}',
                    ha='center',
                    va='center',
                    fontsize=10,
                    fontweight='bold',
                    color=text_color,
                    bbox=dict(
                        boxstyle='round,pad=0.16,rounding_size=0.10',
                        facecolor=box_facecolor,
                        edgecolor=box_edgecolor,
                        linewidth=0.45,
                    ),
                    clip_on=True,
                    zorder=4,
                )
        
        plt.tight_layout()

        # Save figure
        output_path = output_dir / f'build_time_degradation_{config_name}.png'
        plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
        logger.info(f'Saved degradation heatmap to {output_path}')
        plt.close()

        # Generate statistics
        stats_text = f"BUILD TIME DEGRADATION ANALYSIS - {config_name}\n"
        stats_text += "=" * 80 + "\n\n"
        stats_text += "VISUALIZATION: Degradation Matrix (Timeline Heatmap)\n"
        stats_text += "  - Rows: Python (top), Rust (bottom)\n"
        stats_text += "  - Columns: Batches 1 through {}\n".format(n_batches)
        stats_text += "  - Color: Cool (fast) to Hot (slow) insertion time\n\n"
        stats_text += "=" * 80 + "\n"
        stats_text += f"BATCH-BY-BATCH INSERTION TIMES:\n"
        stats_text += "-" * 80 + "\n\n"
        stats_text += f"{'Batch':<8} {'Python (s)':<15} {'Rust (s)':<15} {'Ratio (P/R)':<15}\n"
        stats_text += "-" * 80 + "\n"

        for batch_idx in range(n_batches):
            py_time = python_times[batch_idx]
            ru_time = rust_times[batch_idx]
            ratio = py_time / ru_time if ru_time > 0 else np.inf
            stats_text += f"{batch_idx+1:<8} {py_time:<15.2f} {ru_time:<15.2f} {ratio:<15.2f}x\n"

        # Summary statistics
        stats_text += "\n" + "=" * 80 + "\n"
        stats_text += "SUMMARY STATISTICS:\n"
        stats_text += "-" * 80 + "\n\n"

        stats_text += "PYTHON:\n"
        stats_text += f"  Mean insertion time:  {np.mean(python_times):.2f}s\n"
        stats_text += f"  Min:                  {np.min(python_times):.2f}s (batch {np.argmin(python_times) + 1})\n"
        stats_text += f"  Max:                  {np.max(python_times):.2f}s (batch {np.argmax(python_times) + 1})\n"
        stats_text += f"  Std Dev:              {np.std(python_times):.2f}s\n\n"

        stats_text += "RUST:\n"
        stats_text += f"  Mean insertion time:  {np.mean(rust_times):.2f}s\n"
        stats_text += f"  Min:                  {np.min(rust_times):.2f}s (batch {np.argmin(rust_times) + 1})\n"
        stats_text += f"  Max:                  {np.max(rust_times):.2f}s (batch {np.argmax(rust_times) + 1})\n"
        stats_text += f"  Std Dev:              {np.std(rust_times):.2f}s\n\n"

        # Speedup
        mean_ratio = np.mean(python_times) / np.mean(rust_times)
        stats_text += "SPEEDUP (Python / Rust):\n"
        stats_text += f"  Mean speedup:         {mean_ratio:.2f}x\n"
        stats_text += f"  Min speedup:          {np.min(python_times / rust_times):.2f}x (batch {np.argmin(python_times / rust_times) + 1})\n"
        stats_text += f"  Max speedup:          {np.max(python_times / rust_times):.2f}x (batch {np.argmax(python_times / rust_times) + 1})\n"
        
        stats_file = output_dir / f'build_time_degradation_{config_name}_statistics.txt'
        with open(stats_file, 'w') as f:
            f.write(stats_text)

        
    except Exception as e:
        logger.error(f'Error processing {config_name}: {e}')


def visualize_build_time_indexes(experiment_dir: Path) -> None:
    """
    Create degradation matrices comparing LMI, IVFFlat, and Rust (Dynamic Learned Index)
    for each available dataset using 10_10k configuration.
    
    Visualization: Horizontal grid (heatmap)
    - Rows (Y-axis): Implementations (LMI, IVFFlat, Rust)
    - Columns (X-axis): Sequential batches (1-20)
    - Color intensity: Insertion time (cool-to-hot color scale)
    """
    dynamic_root = experiment_dir / 'dynamic'
    output_dir = experiment_dir / 'visualization'
    output_dir.mkdir(exist_ok=True)
    
    if not dynamic_root.exists():
        logger.warning(f'dynamic directory not found at {dynamic_root}')
        return
    
    # Find all available datasets by checking for bs_10_10k_* directories in each implementation
    available_configs = set()
    for impl_dir in dynamic_root.glob('*'):
        if impl_dir.is_dir():
            """ Create a degradation matrix heatmap for a specific Python-Rust configuration pair.
    
            Loads insertion times from build_insert_df.csv and creates a 2D heatmap
            with batches on x-axis and implementations on y-axis.
            """
        return
    
    # Process each configuration
    for config_name in sorted(available_configs):
        lmi_csv = dynamic_root / 'lmi' / config_name / 'build_insert_df.csv'
        ivflat_csv = dynamic_root / 'ivflat' / config_name / 'build_insert_df.csv'
        rust_csv = dynamic_root / 'rust' / config_name / 'build_insert_df.csv'
        
        # Check all paths exist
        all_exist = True
        for impl_name, csv_path in [('LMI', lmi_csv), ('IVFFlat', ivflat_csv), ('Rust', rust_csv)]:
            if not csv_path.exists():
                logger.debug(f'{impl_name} configuration not found at {csv_path}')
                all_exist = False
        
        if not all_exist:
            logger.debug(f'Not all three implementations available for {config_name}')
            continue
        
        _create_build_time_degradation_heatmap_indexes(config_name, lmi_csv, ivflat_csv, rust_csv, output_dir)


def _create_build_time_degradation_heatmap_indexes(config_name: str, lmi_csv: Path, ivflat_csv: Path, rust_csv: Path, output_dir: Path) -> None:
    """
    Create a degradation matrix heatmap comparing three index implementations.
    
    Loads insertion times from build_insert_df.csv and creates a 2D heatmap
    with batches on x-axis and implementations on y-axis.
    """
    try:
        # Load data
        lmi_df = pd.read_csv(lmi_csv)
        ivflat_df = pd.read_csv(ivflat_csv)
        rust_df = pd.read_csv(rust_csv)
        
        # Extract insertion times (total_time column)
        lmi_times = lmi_df['total_time'].values
        ivflat_times = ivflat_df['total_time'].values
        rust_times = rust_df['total_time'].values
        
        # Ensure same length (use minimum)
        min_len = min(len(lmi_times), len(ivflat_times), len(rust_times))
        lmi_times = lmi_times[:min_len]
        ivflat_times = ivflat_times[:min_len]
        rust_times = rust_times[:min_len]
        
        # Stack into a matrix: rows = [LMI, IVFFlat, Rust], columns = batches
        matrix = np.array([lmi_times, ivflat_times, rust_times])
        n_batches = matrix.shape[1]
        
        # Create figure
        fig, ax = plt.subplots(figsize=(16, 7))
        
        # Create heatmap with cool-to-hot colormap
        im = ax.imshow(matrix, cmap='coolwarm', aspect='auto', interpolation='nearest')
        
        # Set axis labels
        ax.set_ylabel('Implementation', fontweight='bold', fontsize=12)
        ax.set_xlabel('Batch Number', fontweight='bold', fontsize=12)
        ax.set_yticks([0, 1, 2])
        ax.set_yticklabels(['LMI', 'IVFFlat', 'Rust'], fontsize=11)
        
        # Set x-axis ticks to show batch numbers
        batch_ticks = list(range(0, n_batches, max(1, n_batches // 10)))
        if n_batches - 1 not in batch_ticks:
            batch_ticks.append(n_batches - 1)
        ax.set_xticks(batch_ticks)
        ax.set_xticklabels([str(i + 1) for i in batch_ticks], fontsize=10)
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Insertion Time (seconds)', fontweight='bold', fontsize=11)
        
        # Title
        ax.set_title('Build Time Degradation Matrix: Index Comparison (LMI vs IVFFlat vs DLI)\nInsertion Time per Batch (Cool→Hot)',
                fontweight='bold', fontsize=14)
        
        # Add grid for clarity
        ax.set_xticks(np.arange(n_batches) - 0.5, minor=True)
        ax.set_yticks(np.arange(3) - 0.5, minor=True)
        ax.grid(which='minor', color='white', linestyle='-', linewidth=0.5)

        # Annotate each cell so the exact time is visible directly in the heatmap.
        for row_idx, row_values in enumerate(matrix):
            for col_idx, value in enumerate(row_values):
                rgba = im.cmap(im.norm(value))
                luminance = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                text_color = 'white' if luminance < 0.55 else 'black'
                box_facecolor = (0.05, 0.07, 0.10, 0.40) if text_color == 'white' else (1, 1, 1, 0.30)
                box_edgecolor = (1, 1, 1, 0.16) if text_color == 'white' else (0, 0, 0, 0.10)
                ax.text(
                    col_idx,
                    row_idx,
                    f'{value:.1f}',
                    ha='center',
                    va='center',
                    fontsize=10,
                    fontweight='bold',
                    color=text_color,
                    bbox=dict(
                        boxstyle='round,pad=0.16,rounding_size=0.10',
                        facecolor=box_facecolor,
                        edgecolor=box_edgecolor,
                        linewidth=0.45,
                    ),
                    clip_on=True,
                    zorder=4,
                )
        
        plt.tight_layout()
        
        # Save figure
        output_path = output_dir / f'build_time_degradation_{config_name}.png'
        plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
        logger.info(f'Saved degradation heatmap to {output_path}')
        plt.close()
        
        # Generate statistics
        stats_text = f"BUILD TIME DEGRADATION ANALYSIS - Index Comparison ({config_name})\n"
        stats_text += "=" * 80 + "\n\n"
        stats_text += "VISUALIZATION: Degradation Matrix (Timeline Heatmap)\n"
        stats_text += "  - Rows: LMI, IVFFlat, Rust (Dynamic Learned Index)\n"
        stats_text += "  - Columns: Batches 1 through {}\n".format(n_batches)
        stats_text += "  - Color: Cool (fast) to Hot (slow) insertion time\n\n"
        stats_text += "=" * 80 + "\n"
        stats_text += f"BATCH-BY-BATCH INSERTION TIMES:\n"
        stats_text += "-" * 80 + "\n\n"
        stats_text += f"{'Batch':<8} {'LMI (s)':<15} {'IVFFlat (s)':<18} {'Rust (s)':<15}\n"
        stats_text += "-" * 80 + "\n"

        for batch_idx in range(n_batches):
            lmi_time = lmi_times[batch_idx]
            ivflat_time = ivflat_times[batch_idx]
            ru_time = rust_times[batch_idx]
            stats_text += f"{batch_idx+1:<8} {lmi_time:<15.2f} {ivflat_time:<18.2f} {ru_time:<15.2f}\n"

        # Summary statistics
        stats_text += "\n" + "=" * 80 + "\n"
        stats_text += "SUMMARY STATISTICS:\n"
        stats_text += "-" * 80 + "\n\n"

        stats_text += "LMI:\n"
        stats_text += f"  Mean insertion time:  {np.mean(lmi_times):.2f}s\n"
        stats_text += f"  Min:                  {np.min(lmi_times):.2f}s (batch {np.argmin(lmi_times) + 1})\n"
        stats_text += f"  Max:                  {np.max(lmi_times):.2f}s (batch {np.argmax(lmi_times) + 1})\n"
        stats_text += f"  Std Dev:              {np.std(lmi_times):.2f}s\n\n"

        stats_text += "IVFFlat:\n"
        stats_text += f"  Mean insertion time:  {np.mean(ivflat_times):.2f}s\n"
        stats_text += f"  Min:                  {np.min(ivflat_times):.2f}s (batch {np.argmin(ivflat_times) + 1})\n"
        stats_text += f"  Max:                  {np.max(ivflat_times):.2f}s (batch {np.argmax(ivflat_times) + 1})\n"
        stats_text += f"  Std Dev:              {np.std(ivflat_times):.2f}s\n\n"

        stats_text += "RUST (Dynamic Learned Index):\n"
        stats_text += f"  Mean insertion time:  {np.mean(rust_times):.2f}s\n"
        stats_text += f"  Min:                  {np.min(rust_times):.2f}s (batch {np.argmin(rust_times) + 1})\n"
        stats_text += f"  Max:                  {np.max(rust_times):.2f}s (batch {np.argmax(rust_times) + 1})\n"
        stats_text += f"  Std Dev:              {np.std(rust_times):.2f}s\n\n"

        # Speedup comparisons
        stats_text += "SPEEDUP COMPARISONS:\n"
        stats_text += "-" * 80 + "\n"

        lmi_vs_rust = np.mean(lmi_times) / np.mean(rust_times)
        ivflat_vs_rust = np.mean(ivflat_times) / np.mean(rust_times)
        lmi_vs_ivflat = np.mean(lmi_times) / np.mean(ivflat_times)

        stats_text += f"LMI vs Rust:          {lmi_vs_rust:.2f}x (LMI slower)\n"
        stats_text += f"IVFFlat vs Rust:      {ivflat_vs_rust:.2f}x (IVFFlat slower)\n"
        stats_text += f"LMI vs IVFFlat:       {lmi_vs_ivflat:.2f}x\n"
        
        stats_file = output_dir / f'build_time_degradation_{config_name}_statistics.txt'
        with open(stats_file, 'w') as f:
            f.write(stats_text)

        
    except Exception as e:
        logger.error(f'Error processing {config_name}: {e}')


def visualize_build_time_indexes(experiment_dir: Path) -> None:
    """
    Create degradation matrices comparing LMI, IVFFlat, and Rust (Dynamic Learned Index)
    for each available dataset using 10_10k configuration.
    
    Visualization: Horizontal grid (heatmap)
    - Rows (Y-axis): Implementations (LMI, IVFFlat, Rust)
    - Columns (X-axis): Sequential batches (1-20)
    - Color intensity: Insertion time (cool-to-hot color scale)
    """
    dynamic_root = experiment_dir / 'dynamic'
    output_dir = experiment_dir / 'visualization'
    output_dir.mkdir(exist_ok=True)
    
    if not dynamic_root.exists():
        logger.warning(f'dynamic directory not found at {dynamic_root}')
        return
    
    # Find all available datasets by checking for bs_10_10k_* directories in each implementation
    available_configs = set()
    for impl_dir in dynamic_root.glob('*'):
        if impl_dir.is_dir():
            for config_dir in impl_dir.glob('bs_10_10k_*'):
                if config_dir.is_dir():
                    available_configs.add(config_dir.name)
    
    if not available_configs:
        logger.warning('No bs_10_10k_* configurations found')
        return
    
    # Process each configuration
    for config_name in sorted(available_configs):
        lmi_csv = dynamic_root / 'lmi' / config_name / 'build_insert_df.csv'
        ivflat_csv = dynamic_root / 'ivflat' / config_name / 'build_insert_df.csv'
        rust_csv = dynamic_root / 'rust' / config_name / 'build_insert_df.csv'
        
        # Check all paths exist
        all_exist = True
        for impl_name, csv_path in [('LMI', lmi_csv), ('IVFFlat', ivflat_csv), ('Rust', rust_csv)]:
            if not csv_path.exists():
                logger.debug(f'{impl_name} configuration not found at {csv_path}')
                all_exist = False
        
        if not all_exist:
            logger.debug(f'Not all three implementations available for {config_name}')
            continue
        
        _create_build_time_degradation_heatmap_indexes(config_name, lmi_csv, ivflat_csv, rust_csv, output_dir)


def _create_build_time_degradation_heatmap_indexes(config_name: str, lmi_csv: Path, ivflat_csv: Path, rust_csv: Path, output_dir: Path) -> None:
    """
    Create a degradation matrix heatmap comparing three index implementations.
    
    Loads insertion times from build_insert_df.csv and creates a 2D heatmap
    with batches on x-axis and implementations on y-axis.
    """
    try:
        # Load data
        lmi_df = pd.read_csv(lmi_csv)
        ivflat_df = pd.read_csv(ivflat_csv)
        rust_df = pd.read_csv(rust_csv)
        
        # Extract insertion times (total_time column)
        lmi_times = lmi_df['total_time'].values
        ivflat_times = ivflat_df['total_time'].values
        rust_times = rust_df['total_time'].values
        
        # Ensure same length (use minimum)
        min_len = min(len(lmi_times), len(ivflat_times), len(rust_times))
        lmi_times = lmi_times[:min_len]
        ivflat_times = ivflat_times[:min_len]
        rust_times = rust_times[:min_len]
        
        # Stack into a matrix: rows = [LMI, IVFFlat, Rust], columns = batches
        matrix = np.array([lmi_times, ivflat_times, rust_times])
        n_batches = matrix.shape[1]
        
        # Create figure
        fig, ax = plt.subplots(figsize=(16, 7))
        
        # Create heatmap with cool-to-hot colormap
        im = ax.imshow(matrix, cmap='coolwarm', aspect='auto', interpolation='nearest')
        
        # Set axis labels
        ax.set_ylabel('Implementation', fontweight='bold', fontsize=12)
        ax.set_xlabel('Batch Number', fontweight='bold', fontsize=12)
        ax.set_yticks([0, 1, 2])
        ax.set_yticklabels(['LMI', 'IVFFlat', 'Rust'], fontsize=11)
        
        # Set x-axis ticks to show batch numbers
        batch_ticks = list(range(0, n_batches, max(1, n_batches // 10)))
        if n_batches - 1 not in batch_ticks:
            batch_ticks.append(n_batches - 1)
        ax.set_xticks(batch_ticks)
        ax.set_xticklabels([str(i + 1) for i in batch_ticks], fontsize=10)
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Insertion Time (seconds)', fontweight='bold', fontsize=11)
        
        # Title
        ax.set_title('Build Time Degradation Matrix: Index Comparison (LMI vs IVFFlat vs DLI)\nInsertion Time per Batch (Cool→Hot)',
                    fontweight='bold', fontsize=14)
        
        # Add grid for clarity
        ax.set_xticks(np.arange(n_batches) - 0.5, minor=True)
        ax.set_yticks(np.arange(3) - 0.5, minor=True)
        ax.grid(which='minor', color='white', linestyle='-', linewidth=0.5)

        # Keep the heatmap uncluttered: color encodes the timings.
        
        plt.tight_layout()
        
        # Save figure
        output_path = output_dir / f'build_time_degradation_indexes_{config_name}.png'
        plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
        logger.info(f'Saved index comparison heatmap to {output_path}')
        plt.close()
        
        # Generate statistics
        stats_text = f"BUILD TIME DEGRADATION ANALYSIS - Index Comparison ({config_name})\n"
        stats_text += "=" * 80 + "\n\n"
        stats_text += "VISUALIZATION: Degradation Matrix (Timeline Heatmap)\n"
        stats_text += "  - Rows: LMI, IVFFlat, DLI\n"
        stats_text += "  - Columns: Batches 1 through {}\n".format(n_batches)
        stats_text += "  - Color: Cool (fast) to Hot (slow) insertion time\n\n"
        stats_text += "=" * 80 + "\n"
        stats_text += f"BATCH-BY-BATCH INSERTION TIMES:\n"
        stats_text += "-" * 80 + "\n\n"
        stats_text += f"{'Batch':<8} {'LMI (s)':<15} {'IVFFlat (s)':<18} {'Rust (s)':<15}\n"
        stats_text += "-" * 80 + "\n"
        
        for batch_idx in range(n_batches):
            lmi_time = lmi_times[batch_idx]
            ivflat_time = ivflat_times[batch_idx]
            ru_time = rust_times[batch_idx]
            stats_text += f"{batch_idx+1:<8} {lmi_time:<15.2f} {ivflat_time:<18.2f} {ru_time:<15.2f}\n"
        
        # Summary statistics
        stats_text += "\n" + "=" * 80 + "\n"
        stats_text += "SUMMARY STATISTICS:\n"
        stats_text += "-" * 80 + "\n\n"
        
        stats_text += "LMI:\n"
        stats_text += f"  Mean insertion time:  {np.mean(lmi_times):.2f}s\n"
        stats_text += f"  Min:                  {np.min(lmi_times):.2f}s (batch {np.argmin(lmi_times) + 1})\n"
        stats_text += f"  Max:                  {np.max(lmi_times):.2f}s (batch {np.argmax(lmi_times) + 1})\n"
        stats_text += f"  Std Dev:              {np.std(lmi_times):.2f}s\n\n"
        
        stats_text += "IVFFlat:\n"
        stats_text += f"  Mean insertion time:  {np.mean(ivflat_times):.2f}s\n"
        stats_text += f"  Min:                  {np.min(ivflat_times):.2f}s (batch {np.argmin(ivflat_times) + 1})\n"
        stats_text += f"  Max:                  {np.max(ivflat_times):.2f}s (batch {np.argmax(ivflat_times) + 1})\n"
        stats_text += f"  Std Dev:              {np.std(ivflat_times):.2f}s\n\n"
        
        stats_text += "DLI:\n"
        stats_text += f"  Mean insertion time:  {np.mean(rust_times):.2f}s\n"
        stats_text += f"  Min:                  {np.min(rust_times):.2f}s (batch {np.argmin(rust_times) + 1})\n"
        stats_text += f"  Max:                  {np.max(rust_times):.2f}s (batch {np.argmax(rust_times) + 1})\n"
        stats_text += f"  Std Dev:              {np.std(rust_times):.2f}s\n\n"
        
        # Speedup comparisons
        stats_text += "SPEEDUP COMPARISONS:\n"
        stats_text += "-" * 80 + "\n"
        
        lmi_vs_rust = np.mean(lmi_times) / np.mean(rust_times)
        ivflat_vs_rust = np.mean(ivflat_times) / np.mean(rust_times)
        lmi_vs_ivflat = np.mean(lmi_times) / np.mean(ivflat_times)
        
        stats_text += f"LMI vs Rust:          {lmi_vs_rust:.2f}x (LMI slower)\n"
        stats_text += f"IVFFlat vs Rust:      {ivflat_vs_rust:.2f}x (IVFFlat slower)\n"
        stats_text += f"LMI vs IVFFlat:       {lmi_vs_ivflat:.2f}x\n"
        
        stats_file = output_dir / f'build_time_degradation_indexes_{config_name}_statistics.txt'
        with open(stats_file, 'w') as f:
            f.write(stats_text)

        
    except Exception as e:
        logger.error(f'Error creating index comparison heatmap: {e}')


def visualize_quantization(experiment_dir: Path) -> None:
    """Visualize quantization experiments as split violins.

    Compares four configurations across repeated runs:
    - f32 normal
    - f32 quantized
    - f16 normal
    - f16 quantized

    Layout:
    - Two horizontal panels side-by-side
    - Left: Recall distribution
    - Right: QPS distribution
    - Y-axis: categorical rows for f32 and f16
    - Split violin: top half = Normal runs, bottom half = Quantized runs
    """
    quantization_dir = experiment_dir / 'quantization'
    output_dir = experiment_dir / 'visualization'
    output_dir.mkdir(exist_ok=True)
    
    # Configuration directory names - handle both naming conventions
    config_patterns = {
        'f32_normal': ['rust_f32_normal'],
        'f32_quantized': ['rust-f32_f32_quantized', 'rust_f32_quantized'],
        'f16_normal': ['rust_f16_normal'],
        'f16_quantized': ['rust-f16_f16_quantized', 'rust_f16_quantized'],
    }
    
    # Load data from each configuration.
    # Each CSV may contain multiple runs stacked row-wise, so we keep all rows.
    results: dict[str, pd.DataFrame] = {}
    
    for config_key, possible_names in config_patterns.items():
        for possible_name in possible_names:
            search_results_csv = quantization_dir / possible_name / 'search_results.csv'
            if search_results_csv.exists():
                df = pd.read_csv(search_results_csv)
                results[config_key] = df
                break
        
        if config_key not in results:
            logger.warning(f'No results found for {config_key}')
    
    if len(results) < 4:
        logger.error(f'Only found {len(results)}/4 configurations. Cannot create dumbbell plot.')
        return
    
    # Extract metrics
    if 'avg_recall' not in results['f32_normal'].columns or 'queries_per_second' not in results['f32_normal'].columns:
        logger.error('Required metrics (avg_recall, queries_per_second) not found.')
        return
    def _as_series(df: pd.DataFrame, column: str) -> np.ndarray:
        values = pd.to_numeric(df[column], errors='coerce').dropna().to_numpy(dtype=float)
        return values

    def _gaussian_kde(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]
        if values.size == 0:
            return np.zeros_like(grid)
        if values.size == 1:
            center = values[0]
            spread = max(abs(center) * 0.02, 1e-6)
            values = np.array([center - spread, center + spread], dtype=float)

        std = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
        q75, q25 = np.percentile(values, [75, 25])
        iqr = float(q75 - q25)
        scale = min(std, iqr / 1.34) if std > 0 and iqr > 0 else max(std, iqr / 1.34, 0.0)
        if not np.isfinite(scale) or scale <= 0:
            scale = max(float(np.std(values)), max(abs(float(np.mean(values))) * 0.01, 1e-6))

        bandwidth = 0.9 * scale * (values.size ** (-1.0 / 5.0))
        if not np.isfinite(bandwidth) or bandwidth <= 0:
            bandwidth = max(float(np.std(values)), max(abs(float(np.mean(values))) * 0.01, 1e-6))
        if not np.isfinite(bandwidth) or bandwidth <= 0:
            bandwidth = 1e-6

        diff = (grid[:, None] - values[None, :]) / bandwidth
        density = np.exp(-0.5 * diff**2).sum(axis=1) / (values.size * bandwidth * np.sqrt(2.0 * np.pi))
        return density

    config_meta = {
        'f32_normal': ('f32', 'normal'),
        'f32_quantized': ('f32', 'quantized'),
        'f16_normal': ('f16', 'normal'),
        'f16_quantized': ('f16', 'quantized'),
    }

    grouped_metrics: dict[str, dict[str, dict[str, np.ndarray]]] = {
        'recall': {'f32': {'normal': np.array([]), 'quantized': np.array([])}, 'f16': {'normal': np.array([]), 'quantized': np.array([])}},
        'qps': {'f32': {'normal': np.array([]), 'quantized': np.array([])}, 'f16': {'normal': np.array([]), 'quantized': np.array([])}},
    }

    for config_key, df in results.items():
        precision, variant = config_meta[config_key]
        grouped_metrics['recall'][precision][variant] = _as_series(df, 'avg_recall')
        grouped_metrics['qps'][precision][variant] = _as_series(df, 'queries_per_second')

    # ===== Split-Violin Plot =====
    fig, (ax_recall, ax_qps) = plt.subplots(1, 2, figsize=(14, 6), sharey=True)

    y_positions = np.array([0, 1], dtype=float)
    y_labels = ['f32', 'f16']
    normal_color = '#17becf'     # teal
    quantized_color = '#d62728'  # crimson
    half_width = 0.38

    def _plot_split_violin(ax: plt.Axes, metric_key: str, xlabel: str, title: str) -> None:
        metric_groups = grouped_metrics[metric_key]
        all_values = [
            values
            for precision in ('f32', 'f16')
            for variant in ('normal', 'quantized')
            for values in [metric_groups[precision][variant]]
            if values.size > 0
        ]
        if not all_values:
            return

        combined_values = np.concatenate(all_values)
        metric_min = float(np.min(combined_values))
        metric_max = float(np.max(combined_values))
        if metric_min == metric_max:
            pad = max(abs(metric_min) * 0.05, 1e-6)
        else:
            pad = max((metric_max - metric_min) * 0.08, 1e-6)

        grid = np.linspace(metric_min - pad, metric_max + pad, 400)
        densities: dict[tuple[str, str], np.ndarray] = {}
        max_density = 0.0
        for precision in ('f32', 'f16'):
            for variant in ('normal', 'quantized'):
                values = metric_groups[precision][variant]
                density = _gaussian_kde(values, grid) if values.size > 0 else np.zeros_like(grid)
                densities[(precision, variant)] = density
                if density.size > 0:
                    max_density = max(max_density, float(np.max(density)))

        scale = half_width / max_density if max_density > 0 else 1.0

        for row_idx, precision in enumerate(('f32', 'f16')):
            center_y = y_positions[row_idx]
            normal_vals = metric_groups[precision]['normal']
            quant_vals = metric_groups[precision]['quantized']
            normal_density = densities[(precision, 'normal')] * scale
            quant_density = densities[(precision, 'quantized')] * scale

            ax.hlines(center_y, grid[0], grid[-1], color='gray', alpha=0.35, linewidth=1.0, linestyle='--', zorder=0)

            if normal_vals.size > 0:
                ax.fill_between(
                    grid,
                    center_y,
                    center_y + normal_density,
                    facecolor=normal_color,
                    edgecolor='black',
                    linewidth=0.8,
                    alpha=0.75,
                    zorder=2,
                )
                ax.plot(grid, center_y + normal_density, color='black', linewidth=0.8, alpha=0.9, zorder=3)
                ax.scatter(
                    [float(np.median(normal_vals))],
                    [center_y + half_width * 0.55],
                    s=18,
                    color='white',
                    edgecolors='black',
                    linewidth=0.7,
                    zorder=4,
                )

            if quant_vals.size > 0:
                ax.fill_between(
                    grid,
                    center_y,
                    center_y - quant_density,
                    facecolor=quantized_color,
                    edgecolor='black',
                    linewidth=0.8,
                    alpha=0.75,
                    zorder=2,
                )
                ax.plot(grid, center_y - quant_density, color='black', linewidth=0.8, alpha=0.9, zorder=3)
                ax.scatter(
                    [float(np.median(quant_vals))],
                    [center_y - half_width * 0.55],
                    s=18,
                    color='white',
                    edgecolors='black',
                    linewidth=0.7,
                    zorder=4,
                )

        ax.set_yticks(y_positions)
        ax.set_yticklabels(y_labels, fontsize=12, fontweight='bold')
        ax.set_ylim(-0.65, 1.65)
        ax.set_xlim(grid[0], grid[-1])
        ax.set_xlabel(xlabel, fontweight='bold', fontsize=12)
        ax.set_title(title, fontweight='bold', fontsize=13)
        ax.grid(True, alpha=0.28, axis='x', linestyle='--')

    _plot_split_violin(ax_recall, 'recall', 'Recall', 'Recall Distribution')
    _plot_split_violin(ax_qps, 'qps', 'QPS', 'QPS Distribution')

    ax_recall.set_ylabel('Precision', fontweight='bold', fontsize=12)

    fig.suptitle('Quantization Trade-offs: Normal vs Quantized', fontweight='bold', fontsize=14, y=0.995)

    legend_elements = [
        Line2D([0], [0], color=normal_color, lw=8, label='Normal'),
        Line2D([0], [0], color=quantized_color, lw=8, label='Quantized'),
    ]
    fig.legend(handles=legend_elements, loc='upper center', ncol=2, fontsize=11, framealpha=0.95, bbox_to_anchor=(0.5, 0.95))

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    output_path = output_dir / 'quantization_dumbbell_tradeoffs.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    logger.info(f'Saved quantization split-violin plot to {output_path}')
    plt.close()

    # ===== Statistics Table =====
    stats_text = 'QUANTIZATION ANALYSIS - SPLIT VIOLIN DISTRIBUTION\n'
    stats_text += '=' * 90 + '\n\n'
    stats_text += 'VISUALIZATION:\n'
    stats_text += '  - Two horizontal panels: Recall and QPS\n'
    stats_text += '  - Y-axis categories: f32 and f16\n'
    stats_text += '  - Top half of each violin: Normal runs\n'
    stats_text += '  - Bottom half of each violin: Quantized runs\n\n'
    stats_text += '=' * 90 + '\n\n'
    stats_text += 'RUN COUNTS AND SUMMARY STATS:\n'
    stats_text += '-' * 90 + '\n'

    for precision in ('f32', 'f16'):
        stats_text += f'\n{precision.upper()}\n'
        for variant in ('normal', 'quantized'):
            config_key = f'{precision}_{variant}'
            df = results[config_key]
            recall_values = _as_series(df, 'avg_recall')
            qps_values = _as_series(df, 'queries_per_second')
            stats_text += f'  {variant.title()}: runs={len(df)}\n'
            stats_text += f'    Recall: mean={np.mean(recall_values):.6f}, std={np.std(recall_values):.6f}, min={np.min(recall_values):.6f}, max={np.max(recall_values):.6f}\n'
            stats_text += f'    QPS:    mean={np.mean(qps_values):.2f}, std={np.std(qps_values):.2f}, min={np.min(qps_values):.2f}, max={np.max(qps_values):.2f}\n'

    stats_text += '\n' + '=' * 90 + '\n'
    stats_text += 'PAIRWISE MEANS:\n'
    stats_text += '-' * 90 + '\n'
    for precision in ('f32', 'f16'):
        normal_recall = _as_series(results[f'{precision}_normal'], 'avg_recall')
        quant_recall = _as_series(results[f'{precision}_quantized'], 'avg_recall')
        normal_qps = _as_series(results[f'{precision}_normal'], 'queries_per_second')
        quant_qps = _as_series(results[f'{precision}_quantized'], 'queries_per_second')
        stats_text += f'\n{precision.upper()}\n'
        stats_text += f'  Recall mean delta (quantized - normal): {np.mean(quant_recall) - np.mean(normal_recall):+.6f}\n'
        stats_text += f'  QPS mean delta (quantized - normal):    {np.mean(quant_qps) - np.mean(normal_qps):+.2f}\n'

    stats_file = output_dir / 'quantization_statistics.txt'
    with open(stats_file, 'w') as f:
        f.write(stats_text)



def visualize_memory_consumption(experiment_dir: Path) -> None:
    """
    Visualize memory consumption over time for Python and Rust implementations.
    
    Features:
    - Parses pidstat memory logs (RSS values in MB)
    - Extracts event timestamps from events.txt
    - Normalizes x-axis based on common events so they appear at same position for both
    - Creates area chart (line plot with colored fill) showing memory usage
    - Displays events as vertical markers and labels for reference
    - Compares Python (blue) and Rust (orange) side-by-side
    """
    memory_dir = experiment_dir / 'memory_consumption'
    
    if not memory_dir.exists():
        logger.warning(f'Memory consumption directory not found: {memory_dir}')
        return
    
    output_dir = experiment_dir / 'visualization'
    output_dir.mkdir(exist_ok=True)
    
    # Parse memory logs and events for both implementations
    implementations = {}
    
    for impl_name in ['python', 'rust']:
        impl_dir = memory_dir / impl_name
        
        # Find memory log file - prefer impl-specific log (e.g., rust_MEM.log over MEM.log)
        mem_logs = list(impl_dir.glob(f'*{impl_name}*MEM.log'))
        if not mem_logs:
            # Fallback to any MEM.log file
            mem_logs = list(impl_dir.glob('*MEM.log'))
        
        if not mem_logs:
            logger.warning(f'No memory log found for {impl_name}')
            continue
        
        # If multiple logs found, prefer the one with implementation name
        if len(mem_logs) > 1 and impl_name in mem_logs[0].name:
            mem_log = mem_logs[0]
        elif len(mem_logs) > 1:
            # Pick the longest one (most data)
            mem_log = max(mem_logs, key=lambda p: p.stat().st_size)
        else:
            mem_log = mem_logs[0]
        
        # Parse memory log - skip header lines, extract timestamp and RSS
        # pidstat format: TIME UID PID minflt/s majflt/s VSZ RSS %MEM Command
        timestamps = []
        rss_values = []
        start_time = None
        
        with open(mem_log) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('Linux') or line.startswith('UID'):
                    continue
                
                parts = line.split()
                if len(parts) >= 7:
                    try:
                        # Extract time (HH:MM:SS format)
                        time_str = parts[0]
                        h, m, s = map(int, time_str.split(':'))
                        
                        # Convert to absolute seconds since midnight
                        abs_seconds = h * 3600 + m * 60 + s
                        
                        # Set start time on first entry
                        if start_time is None:
                            start_time = abs_seconds
                        
                        # Calculate elapsed seconds relative to start
                        elapsed = abs_seconds - start_time
                        
                        # RSS is in column 6 (0-indexed), value in KB, convert to MB
                        rss = int(parts[6]) / 1024.0
                        
                        timestamps.append(elapsed)
                        rss_values.append(rss)
                    except (ValueError, IndexError):
                        continue
        
        # Parse events file
        events_file = impl_dir / 'events.txt'
        events = {}  # event_name -> elapsed_seconds
        
        if events_file.exists():
            with open(events_file) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    
                    parts = line.split()
                    # Format: HH:MM:SS [AM/PM] elapsed_seconds event_name
                    # Example: 11:17:47 AM     0.00s   experiment_started
                    if len(parts) >= 4:
                        try:
                            # elapsed_seconds includes 's' at the end
                            elapsed_str = parts[2].rstrip('s')
                            event_name = parts[3]
                            
                            elapsed = float(elapsed_str)
                            events[event_name] = elapsed
                        except (ValueError, IndexError):
                            continue
        
        implementations[impl_name] = {
            'timestamps': np.array(timestamps),
            'rss': np.array(rss_values),
            'events': events,
        }
    
    if len(implementations) < 2:
        logger.error('Could not load both Python and Rust implementations')
        return
    
    # Get common events for x-axis normalization
    python_events = set(implementations['python']['events'].keys())
    rust_events = set(implementations['rust']['events'].keys())
    common_event_names = sorted(list(python_events & rust_events))
    
    # Sort events by their TIME VALUE, not alphabetically
    # This ensures normalized positions match the temporal order
    python_event_times = implementations['python']['events']
    common_events = sorted(common_event_names, key=lambda e: python_event_times[e])
    
    # Filter to only include events up to and including 'insertion_completed'
    if 'insertion_completed' in common_events:
        cutoff_idx = common_events.index('insertion_completed')
        common_events = common_events[:cutoff_idx + 1]
    
    if not common_events:
        logger.error('No common events found between Python and Rust implementations')
        return
    
    # Find the cutoff time (insertion_completed)
    insertion_cutoff_time = None
    if 'insertion_completed' in implementations['python']['events']:
        insertion_cutoff_time = implementations['python']['events']['insertion_completed']
    
    # Truncate data to insertion_completed event for both implementations
    for impl_name in implementations:
        if insertion_cutoff_time is not None:
            mask = implementations[impl_name]['timestamps'] <= insertion_cutoff_time
            implementations[impl_name]['timestamps'] = implementations[impl_name]['timestamps'][mask]
            implementations[impl_name]['rss'] = implementations[impl_name]['rss'][mask]

    # Create visualization using absolute elapsed time
    fig, ax = plt.subplots(figsize=(16, 8))
    
    color_map = IMPL_COLORS.copy()
    
    # Plot area charts for both implementations
    for impl_name, impl_data in implementations.items():
        timestamps = impl_data['timestamps']
        rss = impl_data['rss']
        
        color = color_map[impl_name]
        
        # Sort by absolute time for proper line drawing
        sort_idx = np.argsort(timestamps)
        timestamps_sorted = timestamps[sort_idx]
        rss_sorted = rss[sort_idx]
        
        # Plot filled area
        ax.fill_between(timestamps_sorted, 0, rss_sorted, alpha=0.25, color=color)
        
        # Plot line on top
        ax.plot(timestamps_sorted, rss_sorted, color=color, linewidth=2.5, 
               label=f'{impl_name.upper()} RSS', marker='o', markersize=2, alpha=0.9)
    
    # Customize axes
    ax.set_xlabel('Elapsed Time (seconds)', fontweight='bold', fontsize=12)
    ax.set_ylabel('Memory Usage (MB)', fontweight='bold', fontsize=12)
    ax.set_title('Memory Consumption Comparison - Python vs Rust\n(Absolute elapsed time, up to insertion completion)', 
                fontweight='bold', fontsize=14)
    ax.grid(True, alpha=0.3, linestyle='--', which='both')
    
    # Legend
    ax.legend(loc='upper left', fontsize=11, framealpha=0.95)
    
    plt.tight_layout()
    output_path = output_dir / 'memory_consumption.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    logger.info(f'Saved memory consumption visualization to {output_path}')
    plt.close()
    
    # Generate statistics
    stats_text = "MEMORY CONSUMPTION ANALYSIS\n"
    stats_text += "=" * 90 + "\n\n"
    stats_text += "SCOPE: Data shown up to and including insertion_completed event\n\n"
    stats_text += "METHODOLOGY:\n"
    stats_text += "  - Memory data: RSS (Resident Set Size) from pidstat\n"
    stats_text += "  - X-axis: Absolute elapsed time (seconds)\n"
    stats_text += "  - Each implementation shown independently on its actual timeline\n"
    stats_text += "  - Events: " + ", ".join(common_events) + "\n"
    stats_text += "\n" + "=" * 90 + "\n\n"
    
    for impl_name, impl_data in implementations.items():
        rss = impl_data['rss']
        stats_text += f"\n{impl_name.upper()} Implementation:\n"
        stats_text += f"  Mean Memory:    {rss.mean():.2f} MB\n"
        stats_text += f"  Min Memory:     {rss.min():.2f} MB\n"
        stats_text += f"  Max Memory:     {rss.max():.2f} MB\n"
        stats_text += f"  Std Dev:        {rss.std():.2f} MB\n"
        
        # Memory at each event
        stats_text += f"\n  Memory at Events:\n"
        for event_name in common_events:
            event_time = impl_data['events'][event_name]
            # Find closest timestamp
            idx = np.argmin(np.abs(impl_data['timestamps'] - event_time))
            mem_at_event = impl_data['rss'][idx]
            stats_text += f"    {event_name:25s}: {mem_at_event:8.2f} MB\n"
    
    # Comparison
    python_rss = implementations['python']['rss']
    rust_rss = implementations['rust']['rss']
    
    stats_text += "\n" + "=" * 90 + "\n"
    stats_text += "COMPARISON:\n"
    stats_text += f"  Mean Memory Reduction (Rust vs Python): "
    stats_text += f"{((python_rss.mean() - rust_rss.mean()) / python_rss.mean() * 100):.2f}%\n"
    stats_text += f"  Peak Memory Reduction (Rust vs Python): "
    stats_text += f"{((python_rss.max() - rust_rss.max()) / python_rss.max() * 100):.2f}%\n"
    
    stats_file = output_dir / 'memory_consumption_statistics.txt'
    with open(stats_file, 'w') as f:
        f.write(stats_text)


def _load_memory_consumption_impl_data(memory_dir: Path, impl_name: str) -> dict[str, object] | None:
    """Load RSS samples and event timestamps for one implementation."""
    impl_dir = memory_dir / impl_name

    mem_logs = list(impl_dir.glob(f'*{impl_name}*MEM.log'))
    if not mem_logs:
        mem_logs = list(impl_dir.glob('*MEM.log'))

    if not mem_logs:
        logger.warning(f'No memory log found for {impl_name}')
        return None

    if len(mem_logs) > 1 and impl_name in mem_logs[0].name:
        mem_log = mem_logs[0]
    elif len(mem_logs) > 1:
        mem_log = max(mem_logs, key=lambda p: p.stat().st_size)
    else:
        mem_log = mem_logs[0]

    timestamps = []
    rss_values = []
    start_time = None

    with open(mem_log) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('Linux') or line.startswith('UID'):
                continue

            parts = line.split()
            if len(parts) >= 7:
                try:
                    time_str = parts[0]
                    h, m, s = map(int, time_str.split(':'))
                    abs_seconds = h * 3600 + m * 60 + s
                    if start_time is None:
                        start_time = abs_seconds
                    elapsed = abs_seconds - start_time
                    rss = int(parts[6]) / 1024.0
                    timestamps.append(elapsed)
                    rss_values.append(rss)
                except (ValueError, IndexError):
                    continue

    events_file = impl_dir / 'events.txt'
    events: dict[str, float] = {}
    if events_file.exists():
        with open(events_file) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) >= 4:
                    try:
                        elapsed_str = parts[2].rstrip('s')
                        event_name = parts[3]
                        events[event_name] = float(elapsed_str)
                    except (ValueError, IndexError):
                        continue

    return {
        'timestamps': np.array(timestamps),
        'rss': np.array(rss_values),
        'events': events,
        'mem_log': mem_log,
    }


def visualize_memory_consumption_indexes(experiment_dir: Path) -> None:
    """Visualize memory consumption for Rust DLI, LMI, and IVFFlat on one timeline."""
    memory_dir = experiment_dir / 'memory_consumption'

    if not memory_dir.exists():
        logger.warning(f'Memory consumption directory not found: {memory_dir}')
        return

    output_dir = experiment_dir / 'visualization'
    output_dir.mkdir(exist_ok=True)

    impl_order = ['rust', 'lmi', 'ivflat']
    label_map = {
        'rust': 'Rust DLI',
        'lmi': 'LMI',
        'ivflat': 'IVFFlat',
    }
    color_map = {
        'rust': IMPL_COLORS.get('rust', '#ff7f0e'),
        'lmi': INDEX_COLORS.get('lmi', '#2ca02c'),
        'ivflat': INDEX_COLORS.get('ivflat', '#9467bd'),
    }

    implementations: dict[str, dict[str, object]] = {}
    for impl_name in impl_order:
        data = _load_memory_consumption_impl_data(memory_dir, impl_name)
        if data is not None:
            implementations[impl_name] = data

    if len(implementations) < 2:
        logger.error('Could not load enough implementations for the Rust/LMI/IVFFlat memory comparison')
        return

    reference_impl = 'rust' if 'rust' in implementations else next(iter(implementations.keys()))
    common_events = sorted(
        set.intersection(*(set(data['events'].keys()) for data in implementations.values())),
        key=lambda event_name: implementations[reference_impl]['events'][event_name],
    )

    if 'insertion_completed' in common_events:
        common_events = common_events[:common_events.index('insertion_completed') + 1]

    if not common_events:
        logger.error('No common events found between Rust, LMI, and IVFFlat implementations')
        return

    for impl_name, impl_data in implementations.items():
        insertion_cutoff_time = impl_data['events'].get('insertion_completed')
        if insertion_cutoff_time is not None:
            mask = impl_data['timestamps'] <= insertion_cutoff_time
            impl_data['timestamps'] = impl_data['timestamps'][mask]
            impl_data['rss'] = impl_data['rss'][mask]

    # Create event position map with absolute times (elapsed seconds)
    event_position_map = {
        event: implementations[reference_impl]['events'][event]
        for event in common_events
    }

    fig, ax = plt.subplots(figsize=(16, 8))

    for impl_name, impl_data in implementations.items():
        timestamps = impl_data['timestamps']
        rss = impl_data['rss']
        color = color_map.get(impl_name, '#333333')

        # Sort by absolute time for proper plotting
        sort_idx = np.argsort(timestamps)
        timestamps_sorted = timestamps[sort_idx]
        rss_sorted = rss[sort_idx]

        ax.fill_between(
            timestamps_sorted,
            0,
            rss_sorted,
            alpha=0.22,
            color=color,
        )
        ax.plot(
            timestamps_sorted,
            rss_sorted,
            color=color,
            linewidth=2.5,
            label=f"{label_map.get(impl_name, impl_name.upper())} RSS",
            marker='o',
            markersize=2,
            alpha=0.92,
        )

    ax.set_xlabel('Elapsed Time (seconds)', fontweight='bold', fontsize=12)
    ax.set_ylabel('Memory Usage (MB)', fontweight='bold', fontsize=12)
    ax.set_title('Memory Consumption Comparison - Rust DLI vs LMI vs IVFFlat\n(Absolute elapsed time, up to insertion completion)',
                fontweight='bold', fontsize=14)
    ax.grid(True, alpha=0.3, linestyle='--', which='both')

    ax.legend(loc='upper left', fontsize=11, framealpha=0.95)

    plt.tight_layout()
    output_path = output_dir / 'memory_consumption_indexes.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    logger.info(f'Saved index memory consumption visualization to {output_path}')
    plt.close()

    stats_text = 'MEMORY CONSUMPTION ANALYSIS - RUST DLI vs LMI vs IVFFLAT\n'
    stats_text += '=' * 90 + '\n\n'
    stats_text += 'SCOPE: Data shown up to and including insertion_completed event\n\n'
    stats_text += 'METHODOLOGY:\n'
    stats_text += '  - Memory data: RSS (Resident Set Size) from pidstat\n'
    stats_text += '  - X-axis: Absolute elapsed time (seconds)\n'
    stats_text += '  - Each implementation shown independently on its actual timeline\n'
    stats_text += '  - Events: ' + ', '.join(common_events) + '\n'
    stats_text += '\n' + '=' * 90 + '\n\n'

    for impl_name in impl_order:
        if impl_name not in implementations:
            continue
        impl_data = implementations[impl_name]
        rss = impl_data['rss']
        label = label_map.get(impl_name, impl_name.upper())
        stats_text += f'\n{label} Implementation:\n'
        stats_text += f'  Mean Memory:    {rss.mean():.2f} MB\n'
        stats_text += f'  Min Memory:     {rss.min():.2f} MB\n'
        stats_text += f'  Max Memory:     {rss.max():.2f} MB\n'
        stats_text += f'  Std Dev:        {rss.std():.2f} MB\n'
        stats_text += f'\n  Memory at Events:\n'
        for event_name in common_events:
            event_time = impl_data['events'][event_name]
            idx = np.argmin(np.abs(impl_data['timestamps'] - event_time))
            mem_at_event = impl_data['rss'][idx]
            stats_text += f'    {event_name:25s}: {mem_at_event:8.2f} MB\n'

    stats_text += '\n' + '=' * 90 + '\n'
    stats_text += 'COMPARISON:\n'
    if 'rust' in implementations:
        rust_rss = implementations['rust']['rss']
        for impl_name in ['lmi', 'ivflat']:
            if impl_name not in implementations:
                continue
            impl_rss = implementations[impl_name]['rss']
            label = label_map.get(impl_name, impl_name.upper())
            stats_text += f'  Mean Memory Reduction ({label} vs Rust DLI): '
            stats_text += f'{((rust_rss.mean() - impl_rss.mean()) / rust_rss.mean() * 100):.2f}%\n'
            stats_text += f'  Peak Memory Reduction ({label} vs Rust DLI): '
            stats_text += f'{((rust_rss.max() - impl_rss.max()) / rust_rss.max() * 100):.2f}%\n'

    stats_file = output_dir / 'memory_consumption_indexes_statistics.txt'
    with open(stats_file, 'w') as f:
        f.write(stats_text)



def visualize_bulk_insert(experiment_dir: Path) -> None:
    """
    Visualize bulk insert performance using parallel coordinates plot.
    
    Compares rust, ivflat, lmi, and rust-bulk implementations.
    Data filtered to ncandidates=50000 only.
    
    Visualization: Parallel Coordinates Plot
    - Three vertical axes side-by-side:
      * Axis 1: Build Time (Logarithmic, inverted so fastest is at top)
      * Axis 2: QPS (Logarithmic, highest at top)
      * Axis 3: Recall (Linear 0.80-1.00, highest at top)
    - Each implementation: single continuous line connecting three points
    """
    output_dir = experiment_dir / 'visualization'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    pareto_dir = experiment_dir / 'pareto_frontier' / '10M'
    
    if not pareto_dir.exists():
        logger.warning(f'10M pareto frontier directory not found: {pareto_dir}')
        return
    
    # Color scheme for implementations
    impl_colors = {
        'rust': IMPL_COLORS['rust'],
        'ivflat': INDEX_COLORS['ivflat'],
        'lmi': INDEX_COLORS['lmi'],
        'rust_bulk': IMPL_COLORS['rust'],  # Same as rust, but we'll use different linestyle
    }
    
    impl_display_names = {
        'rust': 'Rust DLI',
        'ivflat': 'IVFFlat',
        'lmi': 'LMI',
        'rust_bulk': 'Rust DLI Bulk',
    }
    
    impl_linestyles = {
        'rust': '-',
        'ivflat': '--',
        'lmi': ':',
        'rust_bulk': '-.',
    }
    
    # Collect data for each implementation
    impl_data = {}  # {impl_type: {'build_time': float, 'qps': float, 'recall': float}}
    
    for config_dir in sorted(pareto_dir.glob('*')):
        if not config_dir.is_dir():
            continue
        
        search_results_csv = config_dir / 'search_results.csv'
        if not search_results_csv.exists():
            continue
        
        impl_name = config_dir.name
        parts = impl_name.split('_')
        
        if len(parts) < 3:
            continue
        
        try:
            impl_type = parts[0]
            
            # Map to our impl types
            if impl_type == 'rust' and len(parts) > 3 and parts[3] == 'bulk':
                # This handles rust_10_10000_bulk format if present
                impl_type = 'rust_bulk'
            elif impl_type not in ['rust', 'ivflat', 'lmi']:
                continue
            
            if impl_type in impl_data:
                # Skip if we already have data for this impl (take first match)
                continue
            
            arity = int(parts[1])
            bucket_size = int(parts[2])
            
            # Load search results and filter for ncandidates==50000
            df = pd.read_csv(search_results_csv)
            
            # Filter for ncandidates==50000
            filtered_df = df[df['n_candidates'] == 50000]
            
            if filtered_df.empty:
                logger.warning(f'No data with ncandidates=50000 in {impl_name}')
                continue
            
            # Get the last row (most recent run)
            row = filtered_df.iloc[-1]
            
            # Extract metrics
            recall = float(row['avg_recall']) / 100.0  # Normalize from 0-100 to 0-1
            qps = float(row['queries_per_second'])
            
            # Get build time from build_insert_df.csv
            build_csv = config_dir / 'build_insert_df.csv'
            build_time = None
            if build_csv.exists():
                build_df = pd.read_csv(build_csv)
                if not build_df.empty:
                    build_time = float(build_df['total_time'].iloc[-1])
            
            if build_time is None:
                logger.warning(f'Could not extract build time for {impl_name}')
                continue
            
            impl_data[impl_type] = {
                'build_time': build_time,
                'qps': qps,
                'recall': recall,
            }
            
        except (ValueError, IndexError, KeyError) as e:
            logger.warning(f'Error processing {impl_name}: {e}')
            continue
    
    if not impl_data:
        logger.error('No bulk insert data found for any implementation')
        return
    
    # Check which implementations we have
    found_impls = list(impl_data.keys())
    logger.info(f'Found implementations: {found_impls}')
    
    if 'rust_bulk' not in impl_data and 'rust' in impl_data:
        logger.warning('rust_bulk implementation not found (currently running, no data yet)')
    
    # Create figure
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Define three axis positions (x-coordinates)
    axis_positions = [0, 1, 2]
    axis_labels = ['Build Time\n(log, inverted)', 'QPS\n(log)', 'Recall\n(linear 0.80-1.00)']
    
    # Collect min/max for normalization
    build_times = [impl_data[impl]['build_time'] for impl in impl_data]
    qps_values = [impl_data[impl]['qps'] for impl in impl_data]
    recalls = [impl_data[impl]['recall'] for impl in impl_data]
    
    min_build = min(build_times)
    max_build = max(build_times)
    min_qps = min(qps_values)
    max_qps = max(qps_values)
    min_recall = min(recalls)
    max_recall = max(recalls)
    
    # Normalize metrics to 0-1 range for consistent visualization
    def normalize_build_time(bt):
        """Normalize build time: inverted so fastest is at top"""
        if max_build == min_build:
            return 0.5
        # Invert: smaller time → higher position
        normalized = 1.0 - ((bt - min_build) / (max_build - min_build))
        return normalized
    
    def normalize_qps(q):
        """Normalize QPS: higher QPS → higher position"""
        if max_qps == min_qps:
            return 0.5
        normalized = (q - min_qps) / (max_qps - min_qps)
        return normalized
    
    def normalize_recall(r):
        """Normalize recall to 0-1 range"""
        # For recall, we want the full 0.80-1.00 range visible
        # Map 0.80 → 0, 1.00 → 1
        recall_min = 0.80
        recall_max = 1.00
        if r < recall_min:
            normalized = 0.0
        elif r > recall_max:
            normalized = 1.0
        else:
            normalized = (r - recall_min) / (recall_max - recall_min)
        return normalized
    
    # Add parallel vertical lines for each axis to help reading across implementations
    for axis_x in axis_positions:
        ax.axvline(x=axis_x, color='black', linestyle='-', linewidth=0.8, alpha=0.15, zorder=0)
    
    # Plot lines for each implementation
    for impl_type in sorted(impl_data.keys()):
        data = impl_data[impl_type]
        
        # Get normalized y-values for each axis
        y_vals = [
            normalize_build_time(data['build_time']),
            normalize_qps(data['qps']),
            normalize_recall(data['recall']),
        ]
        
        # Get color and linestyle
        color = impl_colors.get(impl_type, '#000000')
        linestyle = impl_linestyles.get(impl_type, '-')
        display_name = impl_display_names.get(impl_type, impl_type.upper())
        
        # Plot the line connecting three axes
        ax.plot(axis_positions, y_vals, marker='o', markersize=10, linewidth=2.5,
               color=color, linestyle=linestyle, label=display_name,
               markeredgecolor='black', markeredgewidth=1, alpha=0.85)
        
        # Add value labels at each point
        for axis_idx, (x, y) in enumerate(zip(axis_positions, y_vals)):
            if axis_idx == 0:
                value_text = f'{data["build_time"]:.2f}s'
            elif axis_idx == 1:
                value_text = f'{data["qps"]:.0f}'
            else:  # recall
                value_text = f'{data["recall"]:.4f}'
            
            # Position text slightly offset from point
            offset = 0.05
            ax.text(x + offset, y, value_text, fontsize=8, ha='left', va='center',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7, edgecolor='gray'))
    
    # Customize axes
    ax.set_xticks(axis_positions)
    ax.set_xticklabels(axis_labels, fontsize=11, fontweight='bold')
    ax.set_xlim(-0.3, 2.3)
    ax.set_ylim(-0.1, 1.1)
    
    # Y-axis represents normalized 0-1 scale
    ax.set_ylabel('Normalized Score (0 = worst, 1 = best)', fontweight='bold', fontsize=11)
    
    # Add horizontal grid lines for easier reading
    ax.grid(True, alpha=0.3, axis='y', linestyle='--')
    
    # Title and legend
    ax.set_title('Bulk Insert Comparison: Parallel Coordinates\n(n_candidates=50000, 10M Dataset)',
                fontweight='bold', fontsize=14)
    ax.legend(loc='upper left', fontsize=11, framealpha=0.95)
    
    plt.tight_layout()
    
    # Save figure
    output_path = output_dir / 'bulk_insert_parallel_coordinates.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    logger.info(f'Saved bulk insert visualization to {output_path}')
    plt.close()
    
    # Generate statistics file
    stats_text = "BULK INSERT ANALYSIS - PARALLEL COORDINATES COMPARISON\n"
    stats_text += "=" * 90 + "\n\n"
    stats_text += "DATASET: 10M vectors\n"
    stats_text += "FILTER: Only rows with n_candidates = 50,000\n\n"
    stats_text += "VISUALIZATION: Parallel Coordinates Plot\n"
    stats_text += "  - Three vertical axes: Build Time (log, inverted), QPS (log), Recall (linear 0.80-1.00)\n"
    stats_text += "  - Each implementation: single continuous line\n"
    stats_text += "  - Values normalized to 0-1 range (0=worst, 1=best)\n"
    stats_text += "  - Values in parentheses show actual metrics\n\n"
    stats_text += "=" * 90 + "\n\n"
    
    # Per-implementation statistics
    stats_text += "DETAILED RESULTS:\n"
    stats_text += "-" * 90 + "\n\n"
    
    for impl_type in sorted(impl_data.keys()):
        data = impl_data[impl_type]
        display_name = impl_display_names.get(impl_type, impl_type.upper())
        
        stats_text += f"{display_name}:\n"
        stats_text += f"  Build Time:     {data['build_time']:10.2f} seconds\n"
        stats_text += f"  QPS:            {data['qps']:10.2f} queries/second\n"
        stats_text += f"  Recall:         {data['recall']:10.6f} (range 0.80-1.00)\n\n"
    
    # Comparative analysis
    stats_text += "=" * 90 + "\n"
    stats_text += "COMPARATIVE ANALYSIS (normalized metrics):\n"
    stats_text += "-" * 90 + "\n\n"
    
    # Find best in each metric
    best_build_impl = min(impl_data, key=lambda x: impl_data[x]['build_time'])
    best_qps_impl = max(impl_data, key=lambda x: impl_data[x]['qps'])
    best_recall_impl = max(impl_data, key=lambda x: impl_data[x]['recall'])
    
    stats_text += f"Best Build Time:  {impl_display_names.get(best_build_impl)} "
    stats_text += f"({impl_data[best_build_impl]['build_time']:.2f}s)\n"
    stats_text += f"Best QPS:         {impl_display_names.get(best_qps_impl)} "
    stats_text += f"({impl_data[best_qps_impl]['qps']:.2f} qps)\n"
    stats_text += f"Best Recall:      {impl_display_names.get(best_recall_impl)} "
    stats_text += f"({impl_data[best_recall_impl]['recall']:.6f})\n\n"
    
    # Speed comparisons
    stats_text += "SPEEDUP RATIOS (Build Time, Rust DLI as baseline if available):\n"
    if 'rust' in impl_data:
        rust_build = impl_data['rust']['build_time']
        for impl_type in sorted(impl_data.keys()):
            if impl_type == 'rust':
                continue
            other_build = impl_data[impl_type]['build_time']
            speedup = other_build / rust_build
            impl_name = impl_display_names.get(impl_type)
            stats_text += f"  {impl_name} vs Rust: {speedup:.2f}x\n"
    
    stats_file = output_dir / 'bulk_insert_statistics.txt'
    with open(stats_file, 'w') as f:
        f.write(stats_text)


def visualize_cold_storage(experiment_dir: Path) -> None:
    """
    Visualize cold storage experiments using parameter sensitivity sweep.

    Layout: Two stacked line charts sharing X-axis (threshold levels).
    - Shared X-axis: cold_level_threshold (0, 1, 2)
    - 4 lines per chart: one for each RAM size (0, 0.5, 1.0, 5.0)
    
    Top Chart (Build Time Impact):
    - Y-axis: Build Time (seconds)
    - Shows how threshold affects build time across all RAM configs
    
    Bottom Chart (Search Throughput Impact):
    - Y-axis: QPS (logarithmic scale)
    - Shows how RAM dominates search performance
    """
    output_dir = experiment_dir / 'visualization'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    cold_storage_root = experiment_dir / 'cold_storage'
    if not cold_storage_root.exists():
        logger.warning(f'Cold storage directory not found: {cold_storage_root}')
        return
    
    # Extract parameters and metrics from all 12 directories
    data_points = {}  # {(level, ram_gb): {'build_time': float, 'qps': float}, ...}
    
    ram_sizes = [0.0, 0.5, 1.0, 5.0]
    levels = [0, 1, 2, 3]
    
    for level in levels:
        for ram_size in ram_sizes:
            # Construct directory name: level_X_ram_YGB
            if ram_size == int(ram_size):
                # For 0GB and 5GB
                dir_name = f'level_{level}_ram_{int(ram_size)}GB'
            else:
                # For 0.5GB and 1GB
                dir_name = f'level_{level}_ram_{ram_size}GB'
            
            exp_dir = cold_storage_root / dir_name
            if not exp_dir.exists():
                logger.warning(f'Directory not found: {exp_dir}')
                continue
            
            # Read build_insert_df.csv for build time
            build_file = exp_dir / 'build_insert_df.csv'
            if not build_file.exists():
                logger.warning(f'build_insert_df.csv not found in {exp_dir}')
                continue
            
            try:
                build_df = pd.read_csv(build_file)
                if 'total_time' not in build_df.columns:
                    logger.warning(f"'total_time' column not found in {build_file}")
                    continue
                build_time = float(build_df['total_time'].iloc[-1])  # Take last row
            except Exception as e:
                logger.warning(f'Error reading build_insert_df.csv in {exp_dir}: {e}')
                continue
            
            # Read search_results.csv for QPS
            search_file = exp_dir / 'search_results.csv'
            if not search_file.exists():
                logger.warning(f'search_results.csv not found in {exp_dir}')
                continue
            
            try:
                search_df = pd.read_csv(search_file)
                if 'queries_per_second' not in search_df.columns:
                    logger.warning(f"'queries_per_second' column not found in {search_file}")
                    continue
                qps = float(search_df['queries_per_second'].iloc[-1])  # Take last row
            except Exception as e:
                logger.warning(f'Error reading search_results.csv in {exp_dir}: {e}')
                continue
            
            data_points[(level, ram_size)] = {
                'build_time': build_time,
                'qps': qps,
                'dir_name': dir_name
            }
    
    if not data_points:
        logger.warning('No valid data points found for cold storage visualization')
        return
    
    # Colors and styles for RAM sizes
    ram_colors = {
        0.0: '#1f77b4',    # blue
        0.5: '#ff7f0e',    # orange
        1.0: '#2ca02c',    # green
        5.0: '#d62728',    # red
    }
    
    # Create figure with stacked subplots sharing X-axis
    fig, (ax_build, ax_qps) = plt.subplots(2, 1, figsize=(11, 10), sharex=True)
    
    # ============= TOP CHART: Build Time vs Threshold =============
    for ram_size in ram_sizes:
        # Collect data for this RAM size across all thresholds
        levels_sorted = sorted(levels)
        build_times_for_ram = []
        
        for level in levels_sorted:
            if (level, ram_size) in data_points:
                build_times_for_ram.append(data_points[(level, ram_size)]['build_time'])
            else:
                build_times_for_ram.append(np.nan)
        
        # Plot line for this RAM size
        ax_build.plot([level + 1 for level in levels_sorted], build_times_for_ram, marker='o', linewidth=2.5, 
                     markersize=8, color=ram_colors[ram_size], label=f'RAM: {ram_size}GB')
    
    ax_build.set_ylabel('Build Time (seconds)', fontsize=12, fontweight='bold')
    ax_build.set_title('Parameter Sensitivity Sweep: Build Time Impact (Top) & Search Performance (Bottom)', 
                      fontsize=13, fontweight='bold', pad=15)
    ax_build.set_xticks([level + 1 for level in levels])
    ax_build.grid(True, alpha=0.3, linestyle='--')
    # Hide x-axis labels on top plot
    ax_build.tick_params(axis='x', labelbottom=False)
    
    # ============= BOTTOM CHART: QPS vs Threshold (Log Scale) =============
    for ram_size in ram_sizes:
        # Collect data for this RAM size across all thresholds
        levels_sorted = sorted(levels)
        qps_for_ram = []
        
        for level in levels_sorted:
            if (level, ram_size) in data_points:
                qps_for_ram.append(data_points[(level, ram_size)]['qps'])
            else:
                qps_for_ram.append(np.nan)
        
        # Plot line for this RAM size
        ax_qps.plot([level + 1 for level in levels_sorted], qps_for_ram, marker='s', linewidth=2.5, 
                   markersize=8, color=ram_colors[ram_size], label=f'RAM: {ram_size}GB')
    
    ax_qps.set_xlabel('Cold Storage Level Threshold', fontsize=12, fontweight='bold')
    ax_qps.set_ylabel('Search Throughput (QPS)', fontsize=12, fontweight='bold')
    ax_qps.set_xticks([level + 1 for level in levels])
    ax_qps.set_yscale('log')
    ax_qps.grid(True, alpha=0.3, linestyle='--', which='both')
    
    # Create single legend for the entire figure
    handles, labels = ax_build.get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper right', fontsize=10, bbox_to_anchor=(0.98, 0.98))
    
    # Adjust layout to minimize gap between subplots
    plt.subplots_adjust(hspace=0.15)
    
    # Save figure
    plot_file = output_dir / 'cold_storage_sensitivity_sweep.png'
    plt.savefig(str(plot_file), dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f'Saved cold storage sensitivity sweep plot to {plot_file}')
    
    # Generate statistics file
    stats_text = "COLD STORAGE PARAMETER SENSITIVITY SWEEP STATISTICS\n"
    stats_text += "=" * 70 + "\n\n"
    stats_text += f"Total parameter combinations: {len(data_points)}\n"
    stats_text += f"Threshold levels: {sorted(set(level for (level, _) in data_points.keys()))}\n"
    stats_text += f"RAM sizes (GB): {sorted(set(ram for (_, ram) in data_points.keys()))}\n\n"
    
    stats_text += "PARAMETER SENSITIVITY ANALYSIS:\n"
    stats_text += "-" * 70 + "\n"
    stats_text += "Dominant Parameter: Threshold (X-axis)"
    stats_text += " - controls build time trajectory\n"
    stats_text += "Secondary Parameter: RAM Size (Lines) - controls QPS separation\n\n"
    
    stats_text += "BUILD TIME SENSITIVITY TO THRESHOLD:\n"
    stats_text += "-" * 70 + "\n"
    
    for ram_size in ram_sizes:
        build_times_for_ram = [data_points[(level, ram_size)]['build_time'] 
                               for level in sorted(levels) if (level, ram_size) in data_points]
        if build_times_for_ram:
            min_bt = min(build_times_for_ram)
            max_bt = max(build_times_for_ram)
            delta = max_bt - min_bt
            pct_change = (delta / min_bt) * 100
            stats_text += f"RAM {ram_size}GB: {min_bt:.1f}s - {max_bt:.1f}s (Δ {delta:.1f}s, {pct_change:.1f}%)\n"
    
    stats_text += "\n" + "=" * 70 + "\n"
    stats_text += "QPS SENSITIVITY TO THRESHOLD (by RAM Size):\n"
    stats_text += "-" * 70 + "\n"
    
    for ram_size in ram_sizes:
        qps_for_ram = [data_points[(level, ram_size)]['qps'] 
                       for level in sorted(levels) if (level, ram_size) in data_points]
        if qps_for_ram:
            min_qps = min(qps_for_ram)
            max_qps = max(qps_for_ram)
            delta = max_qps - min_qps
            pct_change = (delta / min_qps) * 100
            stats_text += f"RAM {ram_size}GB: {min_qps:.2f} - {max_qps:.2f} QPS (Δ {delta:.2f}, {pct_change:.1f}%)\n"
    
    stats_text += "\n" + "=" * 70 + "\n"
    stats_text += "QPS SENSITIVITY TO RAM (across all thresholds):\n"
    stats_text += "-" * 70 + "\n"
    
    for level in sorted(levels):
        qps_for_level = [data_points[(level, ram_size)]['qps'] 
                        for ram_size in ram_sizes if (level, ram_size) in data_points]
        if qps_for_level:
            min_qps = min(qps_for_level)
            max_qps = max(qps_for_level)
            speedup = max_qps / min_qps
            stats_text += f"Level {level}: {min_qps:.2f} - {max_qps:.2f} QPS ({speedup:.2f}x speedup)\n"
    
    stats_text += "\n" + "=" * 70 + "\n"
    stats_text += "KEY INSIGHTS:\n"
    stats_text += "-" * 70 + "\n"
    
    all_build_times = [m['build_time'] for m in data_points.values()]
    all_qps = [m['qps'] for m in data_points.values()]
    
    stats_text += f"1. Build Time Range: {min(all_build_times):.2f}s - {max(all_build_times):.2f}s\n"
    stats_text += f"   (threshold dominates, all RAM sizes move in lockstep)\n"
    stats_text += f"2. QPS Range: {min(all_qps):.2f} - {max(all_qps):.2f} queries/sec\n"
    stats_text += f"   (RAM dominates, {max(all_qps)/min(all_qps):.2f}x separation between configurations)\n"
    stats_text += f"3. Mean Build Time: {np.mean(all_build_times):.2f}s\n"
    stats_text += f"4. Mean QPS: {np.mean(all_qps):.2f} queries/sec\n"
    
    stats_file = output_dir / 'cold_storage_sensitivity_sweep_statistics.txt'
    with open(stats_file, 'w') as f:
        f.write(stats_text)
    logger.info(f'Saved cold storage sensitivity sweep statistics to {stats_file}')


def main() -> None:
    cli()


if __name__ == '__main__':
    main()
