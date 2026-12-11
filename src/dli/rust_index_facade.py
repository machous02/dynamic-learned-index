from __future__ import annotations

import io
import json
import time
from collections import defaultdict
from dataclasses import dataclass
from statistics import mean, median
from typing import TYPE_CHECKING, Any, override

import numpy as np
from loguru import logger
from numpy import empty, float32, int32
from tqdm import tqdm

from dli.abstract_index import AbstractDynamicIndex
from dli.compaction_strategy.bentley_saxe import BentleySaxe
from dli.compaction_strategy.compaction_strategy import CompactionStrategy, RebuildStrategy
from dli.config.train_config import DefaultRetrainStrategy, FromScratchRetrainStrategy
from dli.faiss_facade import DistanceFunction
from dli.learned_index.learned_metric_index import N_NEURONS
from dli.result import (
    BuildResult,
    DeleteStatistics,
    DliBuildResult,
    ExperimentSearchResult,
    RebuildStatistics,
    get_empty_rebuild_stats,
)
from dli.search_strategy import ModelDrivenNormalizedSearchStrategy
from dli.seed import SEED
from dli.statistic import (
    FrameworkCompactionStatistics,
    FrameworkSearchStatistics,
    LevelInsertionStatistics,
    LevelTrainingStatistics,
    PerBucketSearchStatistics,
)
from dli.utils import measure_memory_usage, measure_runtime, time_fmt

IMPORTED_RUST = True
try:
    from py_dynamic_learned_index import DynamicLearnedIndexBuilder, log_init
except ImportError:
    logger.error(
        'Could not import py_dynamic_learned_index. Make sure it is installed and available in the PYTHONPATH.'
    )
    IMPORTED_RUST = False


if TYPE_CHECKING:
    from pathlib import Path

    from torch import Tensor

    from dli.config.dli import DLIConfig
    from dli.config.search import SearchConfig
    from dli.dynamic_learned_index import DynamicLearnedIndex


@dataclass
class RustFrameworkSearchStatistics(FrameworkSearchStatistics):
    model_evaluation_time: int
    bucket_ordering_time: int


class RustIndex(AbstractDynamicIndex):
    def __init__(self, config: DLIConfig, index: DynamicLearnedIndex | None = None) -> None:
        super().__init__()
        self.config = config
        self.log_extractor = RustLogExtractor()
        self.index = index or build_index(config)

    @measure_runtime
    @measure_memory_usage
    def bulk_insert(self, X: Tensor, I: Tensor) -> BuildResult:
        """Insert the dataset through the bulk insert."""
        s = time.time()
        per_objects_insertion_statistics: list[FrameworkCompactionStatistics] = []
        self.index.insert_bulk(X.numpy(), I.numpy().astype(np.uint32))
        build_time = time.time() - s
        logger.info(f'Inserted {len(X)} objects')
        return DliBuildResult(build_time, self.collect_stats(), 'insert', per_objects_insertion_statistics)

    @measure_runtime
    @measure_memory_usage
    def insert_objects_sequentially(self, X: Tensor, I: Tensor) -> BuildResult:
        """Insert the dataset one object at a time."""
        s = time.time()
        per_objects_insertion_statistics: list[FrameworkCompactionStatistics] = []
        for i in range(len(X)):
            index = int(I[i].item())
            self.index.insert(X[i].numpy(), index)
            per_objects_insertion_statistics.append(self.compute_insert_stats())

            # per_objects_insertion_statistics.append(statistics)
            if (i + 1) % (len(X) // 10) == 0:
                logger.info(f'Inserted {((i + 1) / len(X) * 100):.0f}% ({i + 1}) objects')
                logger.info(f'Allocated memory: {self.measure_total_allocated_memory() / 1024**2:.0f} MB')

        build_time = time.time() - s
        logger.info(f'Inserted {len(X)} objects')

        return DliBuildResult(build_time, self.collect_stats(), 'insert', per_objects_insertion_statistics)

    def compute_insert_stats(self) -> FrameworkCompactionStatistics:
        extractor = self.log_extractor
        total_time = extractor.function_time('insert')
        if extractor.has_log('message', 'index:compact'):
            insertion_statistics = [self.compute_level_insertion_statistics()]
            total_model_training_time = extractor.duration_metric('index:compact', 'training_total_time')
            new_level_alloction_time = extractor.duration_metric('index:compact', 'allocation_time')
            n_retrained_indexes = 1 if extractor.single_metric('message', 'index:compact', 'is_retraining') else 0
        else:
            insertion_statistics = []
            total_model_training_time = 0.0
            new_level_alloction_time = 0.0
            n_retrained_indexes = 0
        stats = FrameworkCompactionStatistics(
            total_model_training_time=total_model_training_time,
            total_compaction_time=total_time,
            allocated_new_level=extractor.has_log('message', 'index:new_level'),
            new_level_alloction_time=new_level_alloction_time,
            n_retrained_indexes=n_retrained_indexes,
            insertion_statistics=insertion_statistics,
            total_time=total_time,
            distribution_shifts=None,  # not computed for rust index
        )
        extractor.clean()
        return stats

    def compute_level_insertion_statistics(self) -> LevelInsertionStatistics:
        ev = 'index:compact'
        extractor = self.log_extractor
        training_total = extractor.duration_metric(ev, 'training_total_time')
        allocation_time = extractor.duration_metric(ev, 'allocation_time')
        model_evaluation_time = extractor.duration_metric(ev, 'model_evaluation_time')
        insert_into_level_time = extractor.duration_metric(ev, 'insert_into_level_time')
        return LevelInsertionStatistics(
            level_idx=extractor.single_metric('message', ev, 'level_idx'),
            n_inserted=extractor.single_metric('message', ev, 'data_size'),
            training_statistics=LevelTrainingStatistics(
                level_idx=extractor.single_metric('message', ev, 'level_idx'),
                is_retraining=extractor.single_metric('message', ev, 'is_retraining'),
                model_preparation_time=extractor.duration_metric(ev, 'model_preparation_time'),
                sampling_time=extractor.duration_metric(ev, 'sampling_time'),
                training_prep_time=extractor.duration_metric(ev, 'training_prep_time'),
                training_time=extractor.duration_metric(ev, 'training_time'),
                total_time=training_total,
                stopped_epoch=None,
            ),
            model_evaluation_time=model_evaluation_time,
            insert_into_level_time=insert_into_level_time,
            total_time=allocation_time + training_total + model_evaluation_time + insert_into_level_time,
        )

    @measure_runtime
    def delete_objects_sequentially(self, OIDs: list[int]) -> BuildResult:
        s = time.time()
        delete_stats = []
        for oid in OIDs:
            delete_res = self.index.delete(oid)
            assert delete_res is not None, f'Object with OID {oid} not found in the index'
            (_deleted_array, deleted_id) = delete_res
            assert deleted_id == oid
            delete_stats.append(self.compute_delete_stats())
        end_time = time.time() - s
        logger.info(f'Deleted {len(OIDs)} objects in {time_fmt(end_time)}')
        return DliBuildResult(end_time, self.collect_stats(), 'delete', delete_stats)

    def compute_delete_stats(self) -> DeleteStatistics:
        if self.log_extractor.has_log('message', 'index:delete'):
            affected_level = self.log_extractor.single_metric('message', 'index:delete', 'level_idx')
            delete_from_level = self.log_extractor.function_time('delete_from_level')
        else:
            # buffer
            affected_level = -1
            delete_from_level = 0.0

        if self.log_extractor.has_log('message', 'index:no_rebuild'):
            rebuild_statistics = get_empty_rebuild_stats()
        elif self.log_extractor.has_log('message', 'index:rebuild'):
            degenerated_level = self.log_extractor.single_metric('message', 'index:rebuild', 'level_idx')
            target_level = self.log_extractor.single_metric('message', 'index:compact', 'level_idx')
            if self.log_extractor.has_log('message', 'index:move_data'):
                source_levels = self.log_extractor.single_metric('message', 'index:move_data', 'source_levels').split(
                    ','
                )
            else:
                source_levels = []
            rebuild_statistics = RebuildStatistics(
                degenerated_level_idx=degenerated_level,
                target_level_idx=target_level,
                source_levels=source_levels,
                insertion_statistics=self.compute_level_insertion_statistics(),
                total_time=self.log_extractor.function_time('rebuild'),
            )
        else:
            rebuild_statistics = None
        stats = DeleteStatistics(
            delete_level=affected_level,
            search_time=delete_from_level,
            # delete time in rust is rather minimal and measuring it would make code unnecessary complex
            delete_time=0.0,
            rebuild_time=self.log_extractor.function_time('rebuild', if_missing_zero=True),
            rebuild_statistics=rebuild_statistics,
            total_time=self.log_extractor.function_time('delete'),
            affected_levels=[affected_level] if affected_level != -1 else [],
        )
        self.log_extractor.clean()
        return stats

    @measure_runtime
    @measure_memory_usage
    def search(
        self,
        config: SearchConfig,
        Q: Tensor,
        GT: Tensor,
    ) -> ExperimentSearchResult:
        logger.info(f'DB size: {self.get_n_objects()}')
        n_candidates_per_query = empty(len(Q), dtype=float32)
        per_query_statistics: list[RustFrameworkSearchStatistics] = [None] * len(Q)  # type: ignore

        I = empty((len(Q), config.k), dtype=int32)
        recalls = empty(len(Q), dtype=float32)

        s = time.time()

        for i in tqdm(range(len(Q))):
            I_query, statistics = self.search_single_query(Q[i : i + 1], config)
            I[i, :] = I_query
            n_candidates_per_query[i] = statistics.total_n_candidates
            per_query_statistics[i] = statistics

        # Compute recall
        for i in range(len(Q)):
            found = set((I[i, :] + self.config.add_to_id).tolist())  # type: ignore
            recalls[i] = len(found.intersection(set(GT[i, : config.k].tolist()))) / config.k
        model_eval_time_total = 0
        bucket_ordering_time_total = 0
        linear_search_time = 0
        merge_time = 0
        search_time = 0
        for query_stats in per_query_statistics:
            model_eval_time_total += query_stats.model_evaluation_time
            merge_time += query_stats.merge_time_in_ms
            linear_search_time += query_stats.search_time_in_ms
            search_time += query_stats.total_search_time_in_ms
            bucket_ordering_time_total += query_stats.bucket_ordering_time
        # these stats should be stored in seconds
        merge_time /= 1000
        search_time /= 1000
        linear_search_time /= 1000

        return ExperimentSearchResult(
            config=config,
            database_size=self.get_n_objects(),
            n_queries=len(Q),
            sum_of_recalls=recalls.sum().item(),
            n_candidates_per_query=n_candidates_per_query,
            per_query_statistics=per_query_statistics,
            model_evaluation_time=model_eval_time_total,
            bucket_selection_time=bucket_ordering_time_total,
            linear_search_time=linear_search_time,
            merge_time=merge_time,
            search_time=search_time,
            total_search_time=search_time,
            total_time_in_parallel=time.time() - s,
            batch=1,  # rust impl always process query by query
        )

    def search_single_query(
        self,
        query: Tensor,
        config: SearchConfig,
    ) -> tuple[Tensor, Tensor, FrameworkSearchStatistics]:
        """Search the buckets for k nearest neighbors.

        Parameters
        ----------
        query : Tensor
            Single query vector of shape (1, dimensionality).
        config : SearchConfig
            Search configuration.

        Returns
        -------
        tuple[Tensor, Tensor, SearchStatistics]
            A tuple containing the neighbor distances, neighbor indices, and the search statistics.

        """
        query = query.numpy().squeeze()
        search_strategy = _map_search_strategy(config)
        I = self.index.search(
            query,
            config.k,
            n_candidates=config.n_candidates,
            search_strategy=search_strategy,
        )
        return I, self.compute_search_statistics()

    def compute_search_statistics(self) -> RustFrameworkSearchStatistics:
        bucket_stats: list[PerBucketSearchStatistics] = []  # not supported by rust impl
        stats = RustFrameworkSearchStatistics(
            total_n_candidates=self.log_extractor.single_metric('message', 'index:records2visit', 'visited_records'),
            preparation_time_in_ms=-1,  # this is probably not needed as rust dli doesn't do any preparation
            search_time_in_ms=self.log_extractor.function_time('merge_results') * 1000,
            merge_time_in_ms=0,  # rust does no merging (single flat KNN over pooled candidates)
            total_search_time_in_ms=self.log_extractor.function_time('search') * 1000,
            total_visited_buckets=self.log_extractor.single_metric('message', 'index:records2visit', 'visited_buckets'),
            per_bucket_stats=bucket_stats,
            model_evaluation_time=self.log_extractor.function_time('bucket_selection'),
            bucket_ordering_time=self.log_extractor.function_time('records2visit'),
        )
        self.log_extractor.clean()
        return stats

    def get_n_objects(self) -> int:
        return self.index.occupied()

    def get_n_buckets(self) -> int:
        return self.index.n_buckets()

    def get_n_levels(self) -> int:
        return self.index.n_levels()

    def get_n_empty_buckets(self) -> int:
        return self.index.n_empty_buckets()

    def print_stats(self) -> None:
        logger.info('Index stats:')
        logger.info(
            f'n_buckets = {self.get_n_buckets()}\n \
            n_levels = {self.get_n_levels()}\ntotal objects = {self.get_n_objects()}\n'
            f'empty_buckets = {self.get_n_empty_buckets()}'
        )

    def collect_stats(self) -> dict[str, Any]:
        return {
            'summary': {
                'n_objects': self.get_n_objects(),
                'n_levels': self.get_n_levels(),
                'n_buckets': self.get_n_buckets(),
                'n_empty_buckets': self.get_n_empty_buckets(),
                'total_allocated_memory_in_mb': int(self.measure_total_allocated_memory() / 1024**2),
                # 'total_allocated_memory_for_models_in_mb': int(self.measure_allocated_model_memory() / 1024**2),
                # 'total_allocated_memory_for_buckets_in_mb': int(self.measure_allocated_bucket_memory() / 1024**2),
            },
            'buffer': {
                'n_objects': self.index.buffer_occupied(),
            },
            'levels': [
                {
                    'n_objects': self.index.level_occupied(level_idx),
                    'n_buckets': self.index.level_n_buckets(level_idx),
                    'total_capacity': self.index.level_total_size(level_idx),
                    # matches rust is_level_underutilized: occupied < bucket_size * arity**level_idx
                    'is_degenerated': self.index.level_occupied(level_idx)
                    < self.index.level_total_size(level_idx) // self.config.arity,
                    'n_empty_buckets': self.index.level_n_empty_buckets(level_idx),
                    'percentage_of_empty_buckets': self.index.level_n_empty_buckets(level_idx)
                    / self.index.level_n_buckets(level_idx),
                    'min_occupation': min(
                        self.index.bucket_occupied(level_idx, bucket_idx)
                        for bucket_idx in range(self.index.level_n_buckets(level_idx))
                    ),
                    'avg_occupation': mean(
                        self.index.bucket_occupied(level_idx, bucket_idx)
                        for bucket_idx in range(self.index.level_n_buckets(level_idx))
                    ),
                    'median_occupation': median(
                        self.index.bucket_occupied(level_idx, bucket_idx)
                        for bucket_idx in range(self.index.level_n_buckets(level_idx))
                    ),
                    'max_occupation': max(
                        self.index.bucket_occupied(level_idx, bucket_idx)
                        for bucket_idx in range(self.index.level_n_buckets(level_idx))
                    ),
                    'bucket_space_utilization': self.index.level_occupied(level_idx)
                    / self.index.level_total_size(level_idx),
                }
                for level_idx in range(self.get_n_levels())
            ],
        }

    def measure_total_allocated_memory(self) -> int:
        return self.index.memory_usage()

    @override
    def get_distance_function(self) -> DistanceFunction:
        return self.config.distance_function

    @override
    def dump(self, working_dir: Path) -> None:
        self.index.dump(str(working_dir))

    @staticmethod
    def from_disk(working_dir: str | Path, config: DLIConfig) -> RustIndex:
        return RustIndex(config, index=DynamicLearnedIndexBuilder.from_disk(str(working_dir), dtype=config.dtype))


def build_index(config: DLIConfig) -> RustIndex:
    """Missing to specify:

    dli_config:
        bloom_filter_config
        train_strategy:
            scale_probability
            balance
    """  # noqa: D400, D415
    builder = DynamicLearnedIndexBuilder(config.dtype)
    bucket_size, input_shape = config.bucket_shape
    builder = (
        builder.buffer_size(bucket_size)
        .bucket_size(bucket_size)
        .input_shape(input_shape)
        .distance_fn(map_distance_fn(config.distance_function))
        .arity(config.arity)
        .compaction_strategy(map_compaction_strategy(config.compaction_strategy, config.rebuild_strategy))
        .train_threshold_samples(config.sample_threshold)
        .add_linear_layer(N_NEURONS)
        .add_relu_layer()
        .train_batch_size(256)
        .train_epochs(config.train_config.epochs)
        .retrain_strategy(map_retrain_strategy(config.train_config.retrain_strategy))
        .balance(config.train_config.balance)
        .lr(config.train_config.lr)
        .early_stopping(config.train_config.early_stopping)
        .delete_method(config.deletion_method)
        .quantize(config.quantize)
        .seed(SEED)
    )
    if config.cold_storage_dir is not None:
        builder = (
            builder.cold_storage_dir(str(config.cold_storage_dir))
            .cold_threshold_level(config.cold_threshold_level)
            .cold_cache_size_bytes(int(config.cold_cache_size * (2**30)))
        )

    # optional: make model device use gpu
    # builder = builder.device(gpu:0)

    return builder.build()


# logger can be initialized just once
LOG_BUFFER = io.StringIO()
if IMPORTED_RUST:
    log_init(LOG_BUFFER, 'debug')


class RustLogExtractor:
    def __init__(self):
        self.log_buffer = LOG_BUFFER
        self.__logs = None
        self.__index = defaultdict(list)

    @property
    def logs(self) -> list[dict]:
        if self.__logs is None:
            self.__logs = [json.loads(log.strip()) for log in self.log_buffer.getvalue().split('\n')[:-1]]
            self.__index.clear()
            for log in self.__logs:
                for k, v in log.items():
                    if isinstance(v, (str, int, float, bool)):
                        self.__index[(k, v)].append(log)
        return self.__logs

    def metric(self, key: str, name: str | float | bool) -> list[dict]:  # noqa: FBT001
        # Ensure logs are loaded and indexed
        if self.__logs is None:
            _ = self.logs
        return self.__index.get((key, name), [])

    def function_time(self, name: str, if_missing_zero: bool = False, cummulate: bool = False) -> float:  # noqa: FBT001, FBT002
        metrics = self.metric('function', name)
        if if_missing_zero and len(metrics) == 0:
            return 0.0
        if cummulate and len(metrics):
            return sum(self._parse_time(metric['time']) for metric in metrics)
        assert len(metrics) == 1, metrics
        fn_time = metrics[0]['time']
        return self._parse_time(fn_time)

    @staticmethod
    def _parse_time(fn_time: str) -> float:
        if fn_time.endswith('ms'):
            return float(fn_time[:-2]) / 1000
        if fn_time.endswith('ns'):
            return float(fn_time[:-2]) / 1_000_000_000
        if fn_time.endswith('µs'):
            return float(fn_time[:-2]) / 1_000_000
        if fn_time.endswith('s'):
            return float(fn_time[:-1])
        raise NotImplementedError(f'Unknown time format: {fn_time}')

    def has_log(self, key: str, name: str) -> bool:
        return len(self.metric(key, name)) > 0

    def single_metric(
        self,
        match_key: str,
        match_value: str,
        value_key: str,
        if_missing_zero: bool = False,  # noqa: FBT001, FBT002
    ) -> int | float | str:
        metrics = self.metric(match_key, match_value)
        if if_missing_zero and len(metrics) == 0:
            return 0
        assert len(metrics) == 1, metrics
        return metrics[0][value_key]

    def duration_metric(self, message: str, field: str) -> float:
        """Read a Duration-valued event field (logged as a debug string like '1.23ms')."""
        raw = self.single_metric('message', message, field, if_missing_zero=True)
        return self._parse_time(raw) if isinstance(raw, str) else 0.0

    def clean(self) -> None:
        self.__logs = None
        self.__index.clear()
        self.log_buffer.truncate(0)
        self.log_buffer.seek(0)


def _map_search_strategy(config: SearchConfig) -> str:
    if config.search_strategy is ModelDrivenNormalizedSearchStrategy:
        return 'model'
    raise NotImplementedError(f'_map_search_strategy not implemented for: {config.search_strategy}')


def map_distance_fn(distance_fn: DistanceFunction) -> str:
    match distance_fn:
        case DistanceFunction.INNER_PRODUCT:
            return 'dot'
        case DistanceFunction.L2:
            return 'l2'
        case _:
            raise NotImplementedError


def map_compaction_strategy(compaction_strategy: type[CompactionStrategy], rebuild_strategy: RebuildStrategy) -> str:
    if compaction_strategy == BentleySaxe:
        compaction_strategy_type = 'bentley_saxe'
    else:
        raise NotImplementedError
    match rebuild_strategy:
        case RebuildStrategy.NO_REBUILD:
            return f'{compaction_strategy_type}:no_rebuild'
        case RebuildStrategy.BASIC_REBUILD:
            return f'{compaction_strategy_type}:basic_rebuild'
        case RebuildStrategy.GREEDY_REBUILD:
            return f'{compaction_strategy_type}:greedy_rebuild'
        case _:
            raise NotImplementedError


def map_retrain_strategy(retrain_strategy: DefaultRetrainStrategy) -> str:
    if isinstance(retrain_strategy, FromScratchRetrainStrategy):
        return 'from_scratch'
    if type(retrain_strategy) is DefaultRetrainStrategy:
        return 'no_retrain'
    raise NotImplementedError(f'Rust index does not support retrain strategy: {type(retrain_strategy).__name__}')
