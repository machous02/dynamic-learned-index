from __future__ import annotations

import csv
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, override

import numpy as np
from torch import Tensor

if TYPE_CHECKING:
    from concurrent.futures import Future

"""    Classes for collecting and saving statistics about the index and search performance.
    These are used for the experiment framework to log results in a structured way."""


class ReportableStatistic(ABC):
    """Base class for statistics that can be reported by the index and search methods."""

    @abstractmethod
    def get_df(self) -> dict[str, Any]:
        """Get a dictionary representation of the statistic for saving as a row in a CSV file."""
        raise NotImplementedError

    @abstractmethod
    def get_csv_file_name(self) -> str:
        """Get the name of the CSV file to save this statistic in."""
        raise NotImplementedError

    @abstractmethod
    def get_log_file_name(self) -> str:
        """Get the name of the log file to save this statistic in."""
        raise NotImplementedError

    def save_data(self, root_folder: Path) -> None:
        """Save the data as csv and log in the specified root folder."""
        self.save_logs(root_folder)
        self.save_csv_data(root_folder)

    def save_logs(self, root_folder: Path) -> None:
        """Save the data as a log in the specified root folder."""
        file_name = self.get_log_file_name()
        file_path = root_folder / file_name
        json_data = self.get_json_dump()

        with file_path.open('a', encoding='utf-8') as f:
            f.write(json.dumps(json_data, ensure_ascii=False))
            f.write('\n')

    def save_csv_data(self, root_folder: Path, additional_info: dict[str, Any] | None = None) -> None:
        """Save the data as a row in a CSV file in the specified root folder."""
        df = self.get_df()
        file_name = self.get_csv_file_name()
        file_path = root_folder / file_name

        list_lengths = {len(v) for v in df.values() if isinstance(v, list)}
        is_list_df = len(list_lengths) == 1  # all values are lists of the same length

        if is_list_df:
            n = list_lengths.pop()
            df.update({k: [v] * n for k, v in (additional_info or {}).items()})
        else:
            df.update(additional_info or {})

        with file_path.open(mode='a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=df.keys())

            if f.tell() == 0:
                writer.writeheader()

            if is_list_df:
                n = len(next(iter(df.values())))
                writer.writerows([{k: v[i] for k, v in df.items()} for i in range(n)])
            else:
                writer.writerow(df)

    def exclude_in_dump(self) -> list[str]:
        """Return a list of field names to exclude from the JSON dump."""
        return []

    def get_json_dump(self) -> dict[str, Any]:
        """Get a JSON-serializable dictionary of the statistic, without fields in exclude_in_dump."""
        data: dict[str, Any] = {}
        excluded = set(self.exclude_in_dump())
        for f in fields(self):
            name = f.name
            if name in excluded:
                continue
            obj = getattr(self, name)
            if callable(obj):
                continue
            data[name] = to_json(obj)

        return data


def to_json(obj: Any) -> Any:  # noqa : ANN401, PLR0911, C901
    """Convert a statistic to a JSON-serializable format."""
    if is_dataclass(obj):
        return {f.name: to_json(getattr(obj, f.name)) for f in fields(obj) if not callable(getattr(obj, f.name))}

    if isinstance(obj, Tensor):
        if obj.numel() == 1:
            return obj.item()
        return obj.detach().cpu().tolist()

    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer, np.floating)):
        return obj.item()

    if isinstance(obj, Enum):
        return obj.value

    if isinstance(obj, Path):
        return str(obj)

    if isinstance(obj, dict):
        return {str(k): to_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_json(x) for x in obj]

    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    return str(obj)


@dataclass
class LevelTrainingStatistics:
    level_idx: int  # index of the level being trained
    is_retraining: bool  # whether we are retraining an existing model
    model_preparation_time: float  # if we need to reset weights etc.
    sampling_time: float  # time to sample data for training
    training_prep_time: float  # now creating labels with Kmeans
    training_time: float  # actual training time for n epochs
    total_time: float  # total time for training including all overhead
    stopped_epoch: int  # epoch at which training stopped (only relevant if early stopping is used)


@dataclass
class LevelInsertionStatistics(ReportableStatistic):
    level_idx: int  # index of the level being inserted into
    n_inserted: int  # number of objects inserted into the level
    training_statistics: LevelTrainingStatistics
    model_evaluation_time: float  # time to evaluate model after training
    insert_into_level_time: float  # actual insertion of into the buckets
    total_time: float  # total time for insertion including all overhead
    updated_buckets: dict[int, int]  # mapping from bucket index to number of objects inserted into that bucket
    statistics_recalculation_time: float  # time spent recalculating statistics after insertion
    # for both buckets and level

    @override
    def save_data(self, root_folder: Path) -> None:
        self.save_csv_data(root_folder)

    @override
    def save_logs(self, root_folder: Path) -> None:
        message = 'LevelInsertionStatistics does not support saving logs.'
        raise NotImplementedError(message)

    @override
    def get_csv_file_name(self) -> str:
        return 'insertion_statistics.csv'

    @override
    def get_log_file_name(self) -> str:
        message = 'LevelInsertionStatistics does not support log file name retrieval.'
        raise NotImplementedError(message)

    @override
    def get_df(self) -> dict[str, Any]:
        return {
            'level_idx': self.level_idx,
            'n_inserted': self.n_inserted,
            'is_retraining': self.training_statistics.is_retraining,
            'model_preparation_time': self.training_statistics.model_preparation_time,
            'sampling_time': self.training_statistics.sampling_time,
            'training_prep_time': self.training_statistics.training_prep_time,
            'training_time': self.training_statistics.training_time,
            'training_total_time': self.training_statistics.total_time,
            'model_evaluation_time': self.model_evaluation_time,
            'insert_into_level_time': self.insert_into_level_time,
            'total_time': self.total_time,
            'statistics_recalculation_time': self.statistics_recalculation_time,
            'stopped_epoch': self.training_statistics.stopped_epoch,
        }


def get_empty_train_stats(level_idx: int) -> LevelTrainingStatistics:
    """Get an empty LevelTrainingStatistics object for insertions without training."""
    return LevelTrainingStatistics(
        level_idx=level_idx,
        is_retraining=False,
        model_preparation_time=0.0,
        sampling_time=0.0,
        training_prep_time=0.0,
        training_time=0.0,
        total_time=0.0,
        stopped_epoch=0,
    )


def get_empty_insertion_stats(level_idx: int) -> LevelInsertionStatistics:
    """Get dummy LevelInsertionStatistics for compactions which only insert into the buffer."""
    return LevelInsertionStatistics(
        level_idx=level_idx,
        n_inserted=0,
        training_statistics=get_empty_train_stats(level_idx),
        model_evaluation_time=0.0,
        insert_into_level_time=0.0,
        total_time=0.0,
        updated_buckets={},
    )


@dataclass
class RouterTrainingStatistics(ReportableStatistic):
    success: bool  # whether the training was successful
    feature_creation_time: float
    score_creation_time: float
    score_feature_creation_time: float
    score_model_eval_time: float
    score_bucket_ordering_time: float
    score_bucket_selection_time: float
    score_bucket_search_time: float
    score_bucket_merge_time: float
    score_label_generation_time: float
    total_time: float  # total time for training including all overhead
    regressor_stats: RegressorTrainingStatistics

    @override
    def exclude_in_dump(self) -> list[str]:
        return []

    @override
    def get_csv_file_name(self) -> str:
        return 'router_training_statistics.csv'

    @override
    def get_df(self) -> dict[str, Any]:
        return {
            'success': self.success,
            'feature_creation_time': self.feature_creation_time,
            'score_creation_time': self.score_creation_time,
            'score_feature_creation_time': self.score_feature_creation_time,
            'score_model_eval_time': self.score_model_eval_time,
            'score_bucket_ordering_time': self.score_bucket_ordering_time,
            'score_bucket_selection_time': self.score_bucket_selection_time,
            'score_bucket_search_time': self.score_bucket_search_time,
            'score_bucket_merge_time': self.score_bucket_merge_time,
            'score_label_generation_time': self.score_label_generation_time,
            'total_time': self.total_time,
        } | {f'regressor_{k}': v for k, v in self.regressor_stats.get_df().items()}

    @override
    def get_log_file_name(self) -> str:
        return 'router_training.log'

    @override
    def save_data(self, root_folder: Path) -> None:
        self.save_csv_data(root_folder)


def get_empty_router_training_stats() -> RouterTrainingStatistics:
    return RouterTrainingStatistics(
        success=False,
        feature_creation_time=0.0,
        score_creation_time=0.0,
        score_feature_creation_time=0.0,
        score_model_eval_time=0.0,
        score_bucket_ordering_time=0.0,
        score_bucket_selection_time=0.0,
        score_bucket_search_time=0.0,
        score_bucket_merge_time=0.0,
        score_label_generation_time=0.0,
        total_time=0.0,
        regressor_stats=get_empty_regressor_training_stats(),
    )


@dataclass
class RegressorTrainingStatistics(ReportableStatistic):
    success: bool  # whether the training was successful
    is_retraining: bool  # whether we are retraining an existing model
    training_time: float  # actual training time for n epochs
    stopped_epoch: int  # epoch at which training stopped (only relevant if early stopping is used)
    train_losses: list[float]  # list of training losses for each epoch
    val_losses: list[float] | None  # list of validation losses for each epoch (if early stopping is used)
    per_model_statistics: dict[str, RegressorTrainingStatistics] | None = None  # statistics for each model

    @override
    def exclude_in_dump(self) -> list[str]:
        return []

    @override
    def get_csv_file_name(self) -> str:
        return 'regressor_training_statistics.csv'

    @override
    def get_df(self) -> dict[str, Any]:
        if self.per_model_statistics is not None:
            return {
                'success': self.success,
                'is_retraining': self.is_retraining,
                'total_training_time': self.training_time,
            } | {
                f'{model_name}_{k}': v
                for model_name, model_stats in self.per_model_statistics.items()
                for k, v in model_stats.get_df().items()
            }
        return {
            'success': self.success,
            'is_retraining': self.is_retraining,
            'training_time': self.training_time,
            'stopped_epoch': self.stopped_epoch,
            'train_losses': str(self.train_losses),
            'val_losses': str(self.val_losses) if self.val_losses is not None else None,
        }

    @override
    def get_log_file_name(self) -> str:
        return 'regressor_training.log'

    @override
    def save_data(self, root_folder: Path) -> None:
        self.save_csv_data(root_folder)


def get_empty_regressor_training_stats() -> RegressorTrainingStatistics:
    return RegressorTrainingStatistics(
        False, False, training_time=0.0, stopped_epoch=0, train_losses=[], val_losses=None
    )


@dataclass
class FrameworkCompactionStatistics(ReportableStatistic):
    """Top level statistics returned by the insert function."""

    total_model_training_time: float
    total_compaction_time: float

    allocated_new_level: bool  # Brand new level, not retrained one
    new_level_alloction_time: float  # time to allocate model and buckets for new level

    # both should be max 1 and 1 statistic in case of Bentley-Saxe compaction
    n_retrained_indexes: int  # number of levels that were retrained during compaction
    insertion_statistics: list[
        LevelInsertionStatistics
    ]  # detailed statistics for each level into which we inserted during compaction

    router_training_statistics: (
        Future[RouterTrainingStatistics] | None
    )  # statistics for the router training during compaction, if any
    router_training_time: float

    total_statistics_recalculation_time: float  # time spent recalculating statistics after insertion

    total_time: float  # total time for compaction including all overhead (especially emptying levels)

    def did_compaction(self) -> bool:
        return self.insertion_statistics != []

    @override
    def exclude_in_dump(self) -> list[str]:
        return []

    @override
    def get_csv_file_name(self) -> str:
        return 'compaction_statistics.csv'

    @override
    def get_df(self) -> dict[str, Any]:
        return {
            'total_model_training_time': self.total_model_training_time,
            'total_compaction_time': self.total_compaction_time,
            'router_total_training_time': self.router_training_time,
            'regressor_training_time': self.router_training_statistics.result().regressor_stats.training_time
            if self.router_training_statistics is not None
            else 0.0,
            'router_feature_creation_time': self.router_training_statistics.result().feature_creation_time
            if self.router_training_statistics is not None
            else 0.0,
            'router_score_creation_time': self.router_training_statistics.result().score_creation_time
            if self.router_training_statistics is not None
            else 0.0,
            'router_score_feature_creation_time': self.router_training_statistics.result().score_feature_creation_time
            if self.router_training_statistics is not None
            else 0.0,
            'router_score_model_eval_time': self.router_training_statistics.result().score_model_eval_time
            if self.router_training_statistics is not None
            else 0.0,
            'router_score_bucket_ordering_time': self.router_training_statistics.result().score_bucket_ordering_time
            if self.router_training_statistics is not None
            else 0.0,
            'router_score_bucket_selection_time': self.router_training_statistics.result().score_bucket_selection_time
            if self.router_training_statistics is not None
            else 0.0,
            'router_score_bucket_search_time': self.router_training_statistics.result().score_bucket_search_time
            if self.router_training_statistics is not None
            else 0.0,
            'router_score_bucket_merge_time': self.router_training_statistics.result().score_bucket_merge_time
            if self.router_training_statistics is not None
            else 0.0,
            'router_score_label_generation_time': self.router_training_statistics.result().score_label_generation_time
            if self.router_training_statistics is not None
            else 0.0,
            'total_data_insertion_time': sum(stat.insert_into_level_time for stat in self.insertion_statistics),
            'total_statistics_recalculation_time': self.total_statistics_recalculation_time,
            'allocated_new_level': self.allocated_new_level,
            'new_level_alloction_time': self.new_level_alloction_time,
            'n_retrained_indexes': self.n_retrained_indexes,
            'n_levels_compacted': len(self.insertion_statistics),
            'total_time': self.total_time,
        }

    @override
    def get_log_file_name(self) -> str:
        return 'compaction.log'

    @override
    def save_data(self, root_folder: Path, additional_info: dict[str, Any]) -> None:
        super().save_data(root_folder)
        additional_info['operation'] = 'compact'
        for level_stats in self.insertion_statistics:
            level_stats.save_csv_data(root_folder, additional_info)

        if self.router_training_statistics is not None:
            router_stats = self.router_training_statistics.result()
            router_stats.save_csv_data(root_folder, additional_info)


@dataclass
class PerBucketSearchStatistics:
    n_candidates: int
    recall: float
    search_time_in_ms: float  # exhaustive search time in the bucket
    rank: int
    level_idx: int = 0
    bucket_idx: int = 0
    n_gt_neighbors: int = 0
    bucket_score: float | None = None  # score of the bucket for the query, if available


@dataclass
class FrameworkSearchStatistics(ReportableStatistic):
    total_n_candidates: int

    # Time measurements of all steps of the search method
    preparation_time_in_ms: float  # allocate helper tensors
    search_time_in_ms: float  # linear search in the buckets
    merge_time_in_ms: float  # merge knn from buckets

    total_search_time_in_ms: float  # total time incl. overhead of evaluating recall after each bucket
    # (should not be used for actual search time comparison)

    total_visited_buckets: int
    per_bucket_stats: list[PerBucketSearchStatistics]
    router_scores: dict[tuple[int, ...], float] | None

    @override
    def get_csv_file_name(self) -> str:
        return 'per_query_statistics.csv'

    @override
    def get_log_file_name(self) -> str:
        msg = 'FrameworkSearchStatistics does not support log file name retrieval.'
        raise NotImplementedError(msg)

    def get_interpolated_wasted_effort(self, at_recall: float) -> float:
        total_gt = sum(b.n_gt_neighbors for b in self.per_bucket_stats)
        if total_gt == 0 or at_recall <= 0.0:
            return float('nan')

        target_gt = at_recall * total_gt

        def compute_interpolated_cost(buckets: list[PerBucketSearchStatistics]) -> float:
            cum_candidates = 0
            cum_gt = 0

            for b in buckets:
                if b.n_gt_neighbors == 0:
                    cum_candidates += b.n_candidates
                    continue

                if cum_gt + b.n_gt_neighbors >= target_gt:
                    # Needed ground truth items from this specific bucket
                    needed_gt = target_gt - cum_gt
                    # Fraction of this bucket needed to hit target_gt
                    fraction = needed_gt / b.n_gt_neighbors
                    return cum_candidates + (fraction * b.n_candidates)

                cum_candidates += b.n_candidates
                cum_gt += b.n_gt_neighbors

            # If target_gt exceeds total available GT across all buckets
            return float(cum_candidates)

        # Actual ordering cost
        actual_cost = compute_interpolated_cost(self.per_bucket_stats)

        # Oracle ordering cost (sorted by density)
        oracle_sorting = sorted(
            self.per_bucket_stats,
            key=lambda x: (x.n_gt_neighbors / x.n_candidates) if x.n_candidates > 0 else 0.0,
            reverse=True,
        )
        oracle_cost = compute_interpolated_cost(oracle_sorting)

        if oracle_cost > 0:
            return (actual_cost / oracle_cost) - 1.0

        return float('nan')

    def get_auc_wasted_effort(self) -> float:
        total_gt = sum(b.n_gt_neighbors for b in self.per_bucket_stats)
        if total_gt == 0:
            return float('nan')

        def get_recall_cost_curve(buckets: list[PerBucketSearchStatistics]) -> tuple[np.ndarray, np.ndarray]:
            # Starts at (Recall = 0.0, Cost = 0)
            recalls = [0.0]
            costs = [0.0]
            cum_gt = 0
            cum_cand = 0

            for b in buckets:
                cum_gt += b.n_gt_neighbors
                cum_cand += b.n_candidates
                recalls.append(cum_gt / total_gt)
                costs.append(cum_cand)

            return np.array(recalls), np.array(costs)

        actual_recalls, actual_costs = get_recall_cost_curve(self.per_bucket_stats)

        oracle_sorting = sorted(
            self.per_bucket_stats,
            key=lambda x: (x.n_gt_neighbors / x.n_candidates) if x.n_candidates > 0 else 0.0,
            reverse=True,
        )
        oracle_recalls, oracle_costs = get_recall_cost_curve(oracle_sorting)

        # Integrate Cost over Recall [0, 1] using trapezoidal rule
        auc_actual = np.trapezoid(actual_costs, actual_recalls)
        auc_oracle = np.trapezoid(oracle_costs, oracle_recalls)

        if auc_oracle > 0:
            return (auc_actual / auc_oracle) - 1.0

        return float('nan')

    def get_recall_loss_at_budget(self, candidate_budget: int) -> float:
        total_gt = sum(b.n_gt_neighbors for b in self.per_bucket_stats)
        if total_gt == 0 or candidate_budget <= 0:
            return float('nan')

        def compute_interpolated_recall(buckets: list[PerBucketSearchStatistics]) -> float:
            cum_candidates = 0
            cum_gt = 0

            for b in buckets:
                if b.n_candidates == 0:
                    continue

                if cum_candidates + b.n_candidates >= candidate_budget:
                    remaining_budget = candidate_budget - cum_candidates
                    fraction = remaining_budget / b.n_candidates
                    interpolated_gt = cum_gt + (fraction * b.n_gt_neighbors)
                    return interpolated_gt / total_gt

                cum_candidates += b.n_candidates
                cum_gt += b.n_gt_neighbors

            return cum_gt / total_gt

        actual_recall = compute_interpolated_recall(self.per_bucket_stats)

        oracle_sorting = sorted(
            self.per_bucket_stats,
            key=lambda x: (x.n_gt_neighbors / x.n_candidates) if x.n_candidates > 0 else 0.0,
            reverse=True,
        )
        oracle_recall = compute_interpolated_recall(oracle_sorting)

        # Guaranteed >= 0.0
        return oracle_recall - actual_recall

    def get_modified_wasted_effort(self, at_recall: float) -> float:
        total_gt = sum(b.n_gt_neighbors for b in self.per_bucket_stats)
        if total_gt == 0:
            return float('nan')

        target_gt = at_recall * total_gt

        actual_candidates = np.cumsum([b.n_candidates for b in self.per_bucket_stats])
        actual_gt = np.cumsum([b.n_gt_neighbors for b in self.per_bucket_stats])

        oracle_sorting = sorted(
            self.per_bucket_stats,
            key=lambda x: (x.n_gt_neighbors / x.n_candidates) if x.n_candidates > 0 else 0.0,
            reverse=True,
        )
        oracle_candidates = np.cumsum([b.n_candidates for b in oracle_sorting])
        oracle_gt = np.cumsum([b.n_gt_neighbors for b in oracle_sorting])

        idx_actual = np.searchsorted(actual_gt, target_gt)
        idx_oracle = np.searchsorted(oracle_gt, target_gt)

        if idx_actual < len(actual_candidates) and idx_oracle < len(oracle_candidates):
            actual_objs = actual_candidates[idx_actual]
            oracle_objs = oracle_candidates[idx_oracle]

            actual_gt_objs = actual_gt[idx_actual]
            oracle_gt_objs = oracle_gt[idx_oracle]

            if oracle_objs > 0:
                return (actual_objs / actual_gt_objs) / (oracle_objs / oracle_gt_objs) - 1.0
        return float('nan')

    def get_wasted_effort(self, at_recall: float) -> float:
        """Compute the wasted effort for a given recall level.

        Wasted effort is defined as the ratio of the number of candidates evaluated to achieve a certain recall
        compared to the number of candidates that would have been evaluated by an oracle that knows the ground
        truth.

        Note: This can be negative in some cases. This is due to the discrete nature of the recall and candidate counts.

        """
        total_gt = sum(b.n_gt_neighbors for b in self.per_bucket_stats)
        if total_gt == 0:
            return float('nan')

        target_gt = at_recall * total_gt

        actual_candidates = np.cumsum([b.n_candidates for b in self.per_bucket_stats])
        actual_gt = np.cumsum([b.n_gt_neighbors for b in self.per_bucket_stats])

        oracle_sorting = sorted(self.per_bucket_stats, key=lambda x: x.n_gt_neighbors, reverse=True)
        oracle_candidates = np.cumsum([b.n_candidates for b in oracle_sorting])
        oracle_gt = np.cumsum([b.n_gt_neighbors for b in oracle_sorting])

        idx_actual = np.searchsorted(actual_gt, target_gt)
        idx_oracle = np.searchsorted(oracle_gt, target_gt)

        if idx_actual < len(actual_candidates) and idx_oracle < len(oracle_candidates):
            actual_objs = actual_candidates[idx_actual]
            oracle_objs = oracle_candidates[idx_oracle]

            if oracle_objs > 0:
                return (actual_objs / oracle_objs) - 1.0

        return float('nan')

    # def get_wasted_effort(self, at_recall: float) -> float:
    #     rank = []
    #     n_candidates = []
    #     recall = []

    #     for bucket_stat in self.per_bucket_stats:
    #         rank.append(bucket_stat.rank)
    #         n_candidates.append(bucket_stat.n_candidates)
    #         recall.append(bucket_stat.recall)

    #     cum_n_candidates = np.cumsum(n_candidates)
    #     cum_recall = np.cumsum(recall)

    #     oracle_sorting = sorted(self.per_bucket_stats, key=lambda x: x.n_gt_neighbors, reverse=True)
    #     oracle_rank = []
    #     oracle_n_candidates = []
    #     oracle_recall = []

    #     for i, bucket_stat in enumerate(oracle_sorting, start=1):
    #         oracle_rank.append(i)
    #         oracle_n_candidates.append(bucket_stat.n_candidates)
    #         oracle_recall.append(bucket_stat.recall)

    #     cum_oracle_n_candidates = np.cumsum(oracle_n_candidates)
    #     cum_oracle_recall = np.cumsum(oracle_recall)

    #     idx_actual = np.searchsorted(cum_recall, at_recall)
    #     idx_oracle = np.searchsorted(cum_oracle_recall, at_recall)

    #     if idx_actual < len(cum_n_candidates) and idx_oracle < len(cum_oracle_n_candidates):
    #         actual_objs = cum_n_candidates[idx_actual]
    #         oracle_objs = cum_oracle_n_candidates[idx_oracle]
    #         return (actual_objs / oracle_objs) - 1 if oracle_objs > 0 else float('nan')
    #     return float('nan')

    @override
    def get_df(self) -> dict[str, Any]:
        result: dict[str, list[Any]] = {
            'n_candidates': [],
            'recall': [],
            'search_time_in_ms': [],
            'rank': [],
            'level_idx': [],
            'bucket_idx': [],
            'n_gt_neighbors': [],
            'cumulated_n_candidates': [],
            'oracle_rank': [],
            'bucket_score': [],
            'router_score': [],
        }
        cumulated_n_candidates = 0

        ideal_sorting = sorted(self.per_bucket_stats, key=lambda x: x.n_gt_neighbors, reverse=True)
        oracle_rank_lookup = {id(b): i for i, b in enumerate(ideal_sorting, start=1)}

        def get_router_score(level_idx: int, bucket_idx: int) -> float | None:
            if self.router_scores is None:
                return None

            assert len(self.router_scores) > 0, 'Router scores dictionary is empty.'

            first_key = next(iter(self.router_scores))

            if len(first_key) == 0:
                return self.router_scores.get((), None)

            if len(first_key) == 1:
                return self.router_scores.get((level_idx,), None)

            if len(first_key) == 2:  # noqa: PLR2004
                return self.router_scores.get((level_idx, bucket_idx), None)

            raise ValueError(f'Unexpected key length in router_scores: {len(first_key)}. Expected 0, 1, or 2.')

        for bucket_stat in self.per_bucket_stats:
            cumulated_n_candidates += bucket_stat.n_candidates
            # if bucket_stat.n_gt_neighbors == 0:
            #     continue
            result['n_candidates'].append(bucket_stat.n_candidates)
            result['recall'].append(bucket_stat.recall)
            result['search_time_in_ms'].append(bucket_stat.search_time_in_ms)
            result['rank'].append(bucket_stat.rank)
            result['level_idx'].append(bucket_stat.level_idx)
            result['bucket_idx'].append(bucket_stat.bucket_idx)
            result['n_gt_neighbors'].append(bucket_stat.n_gt_neighbors)
            result['cumulated_n_candidates'].append(cumulated_n_candidates)
            result['oracle_rank'].append(oracle_rank_lookup[id(bucket_stat)])
            result['bucket_score'].append(bucket_stat.bucket_score)
            result['router_score'].append(get_router_score(bucket_stat.level_idx - 1, bucket_stat.bucket_idx))
        return result
