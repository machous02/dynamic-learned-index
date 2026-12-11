from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd
from loguru import logger

from experiments.experiment_evaluation.xmach3.experiment import (
    BatchLoaderContextManager,
    Experiment,
)
from experiments.experiment_evaluation.xmach3.scenario import (
    DatasetDistribution,
    QueryDistribution,
    Scenario,
)
from experiments.experiment_evaluation.xmach3.utils import (
    get_budget_allocation_across_levels,
    get_interpolated_cumulative_recall,
    get_interpolated_wasted_effort,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from experiments.experiment_evaluation.xmach3.experiment import ExperimentBatch


SKIP_ORACLE_TIME: bool = True  # Skip oracle time in compaction statistics, as it is not relevant for comparison


@dataclass
class ScenarioBatchAnalysis:
    batch_id: int
    interpolated_cumulative_recall: pd.DataFrame | None
    interpolated_wasted_effort: pd.DataFrame | None
    search_statistics: pd.DataFrame | None
    found_neighbors_locations: pd.DataFrame | None
    per_level_count: pd.DataFrame | None
    wasted_candidates_per_level: pd.DataFrame | None
    level_budget_allocation: pd.DataFrame | None
    compaction_statistics: pd.DataFrame | None
    feature_importances: pd.DataFrame | None

    def save(self, batch_dir: Path) -> None:
        batch_dir.mkdir(parents=True, exist_ok=True)

        if self.interpolated_cumulative_recall is not None:
            interpolated_cumulative_recall_path = batch_dir / 'interpolated_cumulative_recall.csv'
            self.interpolated_cumulative_recall.to_csv(interpolated_cumulative_recall_path, index=False)

        if self.interpolated_wasted_effort is not None:
            interpolated_wasted_effort_path = batch_dir / 'interpolated_wasted_effort.csv'
            self.interpolated_wasted_effort.to_csv(interpolated_wasted_effort_path, index=False)

        if self.search_statistics is not None:
            search_statistics_path = batch_dir / 'search_statistics.csv'
            self.search_statistics.to_csv(search_statistics_path, index=False)

        if self.found_neighbors_locations is not None:
            found_neighbors_locations_path = batch_dir / 'found_neighbors_locations.csv'
            self.found_neighbors_locations.to_csv(found_neighbors_locations_path, index=False)

        if self.wasted_candidates_per_level is not None:
            wasted_candidates_per_level_path = batch_dir / 'wasted_candidates_per_level.csv'
            self.wasted_candidates_per_level.to_csv(wasted_candidates_per_level_path, index=False)

        if self.per_level_count is not None:
            per_level_count_path = batch_dir / 'per_level_count.csv'
            self.per_level_count.to_csv(per_level_count_path, index=False)

        if self.level_budget_allocation is not None:
            level_budget_allocation_path = batch_dir / 'level_budget_allocation.csv'
            self.level_budget_allocation.to_csv(level_budget_allocation_path, index=False)

        if self.compaction_statistics is not None:
            compaction_statistics_path = batch_dir / 'compaction_statistics.csv'
            self.compaction_statistics.to_csv(compaction_statistics_path, index=False)

        if self.feature_importances is not None:
            feature_importances_path = batch_dir / 'feature_importances.csv'
            self.feature_importances.to_csv(feature_importances_path, index=False)

    @staticmethod
    def load(batch_dir: Path) -> ScenarioBatchAnalysis:
        batch_id = int(batch_dir.name.split('_')[-1])

        interpolated_cumulative_recall_path = batch_dir / 'interpolated_cumulative_recall.csv'
        interpolated_cumulative_recall = None
        if interpolated_cumulative_recall_path.exists():
            interpolated_cumulative_recall = pd.read_csv(interpolated_cumulative_recall_path)

        interpolated_wasted_effort_path = batch_dir / 'interpolated_wasted_effort.csv'
        interpolated_wasted_effort = None
        if interpolated_wasted_effort_path.exists():
            interpolated_wasted_effort = pd.read_csv(interpolated_wasted_effort_path)

        search_statistics_path = batch_dir / 'search_statistics.csv'
        search_statistics = None
        if search_statistics_path.exists():
            search_statistics = pd.read_csv(search_statistics_path)

        found_neighbors_locations_path = batch_dir / 'found_neighbors_locations.csv'
        found_neighbors_locations = None
        if found_neighbors_locations_path.exists():
            found_neighbors_locations = pd.read_csv(found_neighbors_locations_path)

        per_level_count_path = batch_dir / 'per_level_count.csv'
        per_level_count = None
        if per_level_count_path.exists():
            per_level_count = pd.read_csv(per_level_count_path)

        wasted_candidates_per_level_path = batch_dir / 'wasted_candidates_per_level.csv'
        wasted_candidates_per_level = None
        if wasted_candidates_per_level_path.exists():
            wasted_candidates_per_level = pd.read_csv(wasted_candidates_per_level_path)

        level_budget_allocation_path = batch_dir / 'level_budget_allocation.csv'
        level_budget_allocation = None
        if level_budget_allocation_path.exists():
            level_budget_allocation = pd.read_csv(level_budget_allocation_path)

        compaction_statistics_path = batch_dir / 'compaction_statistics.csv'
        compaction_statistics = None
        if compaction_statistics_path.exists():
            compaction_statistics = pd.read_csv(compaction_statistics_path)

        feature_importances_path = batch_dir / 'feature_importances.csv'
        feature_importances = None
        if feature_importances_path.exists():
            feature_importances = pd.read_csv(feature_importances_path)

        return ScenarioBatchAnalysis(
            batch_id=batch_id,
            interpolated_cumulative_recall=interpolated_cumulative_recall,
            interpolated_wasted_effort=interpolated_wasted_effort,
            search_statistics=search_statistics,
            found_neighbors_locations=found_neighbors_locations,
            per_level_count=per_level_count,
            wasted_candidates_per_level=wasted_candidates_per_level,
            level_budget_allocation=level_budget_allocation,
            compaction_statistics=compaction_statistics,
            feature_importances=feature_importances,
        )


@dataclass
class ScenarioAnalysis:
    scenario: Scenario
    search_df: pd.DataFrame
    insert_df: pd.DataFrame
    overview_df: pd.DataFrame
    batches: dict[int, ScenarioBatchAnalysis]

    def save(self, scenario_dir: Path) -> None:
        scenario_dir.mkdir(parents=True, exist_ok=True)
        scenario_file = scenario_dir / 'scenario.txt'
        self.scenario.to_txt(scenario_file)

        for batch_id, batch in self.batches.items():
            batch_dir = scenario_dir / f'batch_{batch_id}'
            batch.save(batch_dir)

        self.search_df.to_csv(scenario_dir / 'search_df.csv', index=False)
        self.insert_df.to_csv(scenario_dir / 'insert_df.csv', index=False)
        self.overview_df.to_csv(scenario_dir / 'overview_df.csv', index=False)

    @staticmethod
    def load(scenario_dir: Path) -> ScenarioAnalysis:
        batches = {}
        for batch_dir in scenario_dir.glob('batch_*'):
            batch = ScenarioBatchAnalysis.load(batch_dir)
            batches[batch.batch_id] = batch

        scenario_file = scenario_dir / 'scenario.txt'
        scenario = Scenario.from_txt(scenario_file)

        search_df_path = scenario_dir / 'search_df.csv'
        search_df = pd.read_csv(search_df_path)

        insert_df_path = scenario_dir / 'insert_df.csv'
        insert_df = pd.read_csv(insert_df_path)

        overview_df_path = scenario_dir / 'overview_df.csv'
        overview_df = pd.read_csv(overview_df_path)

        return ScenarioAnalysis(
            scenario=scenario,
            search_df=search_df,
            insert_df=insert_df,
            overview_df=overview_df,
            batches=batches,
        )


@dataclass
class DatasetAnalysis:
    name: str
    scenarios: dict[Scenario, ScenarioAnalysis]

    def get_combined_search_statistics(self) -> pd.DataFrame:
        search_dfs = []
        for scenario, scenario_analysis in self.scenarios.items():
            search_df = scenario_analysis.search_df.copy()
            search_df['scenario'] = scenario.label
            search_dfs.append(search_df)

        return pd.concat(search_dfs, ignore_index=True)

    def get_combined_insert_statistics(self) -> pd.DataFrame:
        insert_dfs = []
        for scenario, scenario_analysis in self.scenarios.items():
            insert_df = scenario_analysis.insert_df.copy()
            insert_df['scenario'] = scenario.label
            insert_dfs.append(insert_df)

        return pd.concat(insert_dfs, ignore_index=True)

    def get_combined_overview_statistics(self) -> pd.DataFrame:
        df = None
        for scenario, scenario_analysis in self.scenarios.items():
            overview_df = scenario_analysis.overview_df.copy()
            overview_df['hue'] = overview_df['hue'].astype(str)

            if df is None:
                df = overview_df.set_index('hue')
                df.index.name = 'hue'
                continue

            right_df = overview_df.set_index('hue')
            df = df.join(
                right_df,
                how='outer',
                lsuffix='' if df.index.name == 'hue' else None,
                rsuffix=f'_{scenario.label}',
            )

        if df is None:
            logger.warning('No overview statistics found.')
            return pd.DataFrame()

        ips_cols = [col for col in df.columns if 'IPS' in col]
        avg_ips = df[ips_cols].mean(axis=1)
        df['avg_IPS'] = avg_ips

        return df.reset_index()

    def save(self, dataset_dir: Path) -> None:
        dataset_dir.mkdir(parents=True, exist_ok=True)

        for scenario, scenario_analysis in self.scenarios.items():
            scenario_dir = dataset_dir / scenario.identifier
            scenario_analysis.save(scenario_dir)

        self.get_combined_search_statistics().to_csv(dataset_dir / 'combined_search_statistics.csv', index=False)
        self.get_combined_insert_statistics().to_csv(dataset_dir / 'combined_insert_statistics.csv', index=False)
        self.get_combined_overview_statistics().to_csv(dataset_dir / 'combined_overview_statistics.csv', index=False)

    @staticmethod
    def load(analysis_dir: Path, *, only_scenarios: list[Scenario] | None = None) -> DatasetAnalysis:
        name = analysis_dir.name
        scenarios = {}
        for scenario_dir in analysis_dir.iterdir():
            if scenario_dir.is_dir():
                scenario_analysis = ScenarioAnalysis.load(scenario_dir)
                if only_scenarios is not None and scenario_analysis.scenario not in only_scenarios:
                    continue
                scenarios[scenario_analysis.scenario] = scenario_analysis

        return DatasetAnalysis(name=name, scenarios=scenarios)


@dataclass
class Analysis:
    datasets: dict[str, DatasetAnalysis]

    def save(self, analysis_dir: Path) -> None:
        analysis_dir.mkdir(parents=True, exist_ok=True)

        for dataset_name, dataset_analysis in self.datasets.items():
            dataset_dir = analysis_dir / dataset_name
            dataset_analysis.save(dataset_dir)

    @staticmethod
    def load(
        analysis_dir: Path, *, only_datasets: list[str] | None = None, only_scenarios: list[Scenario] | None = None
    ) -> Analysis:
        datasets = {}
        for dataset_dir in analysis_dir.iterdir():
            if dataset_dir.is_dir():
                dataset_analysis = DatasetAnalysis.load(dataset_dir, only_scenarios=only_scenarios)
                if only_datasets is not None and dataset_analysis.name not in only_datasets:
                    continue
                datasets[dataset_dir.name] = dataset_analysis

        return Analysis(datasets=datasets)


class Analyzer:
    def __init__(self, approach_name: str, approach_dir: Path, interesting_batches: list[int]) -> None:
        self.name = approach_name
        self.approach_dir = approach_dir
        self.interesting_batches = interesting_batches

    @staticmethod
    def load_analysis(
        analysis_dir: Path, *, datasets: list[str] | None = None, scenarios: list[Scenario] | None = None
    ) -> Analysis:
        logger.info(f'Loading analysis from: {analysis_dir}')
        return Analysis.load(analysis_dir, only_datasets=datasets, only_scenarios=scenarios)

    @staticmethod
    def select(experiments: list[Experiment], condition: Callable[[Experiment], bool]) -> list[Experiment]:
        return [exp for exp in experiments if condition(exp)]

    def _get_per_query_statistics(self, batches: list[ExperimentBatch]) -> pd.DataFrame:
        per_query_dfs = []
        for batch in batches:
            if batch.per_query_statistics is None:
                continue
            per_query_df = batch.per_query_statistics.copy()
            per_query_df['hue'] = batch.experiment.string_identifier
            per_query_dfs.append(per_query_df)

        if not per_query_dfs:
            logger.warning('No per-query statistics found.')
            return pd.DataFrame()

        return pd.concat(per_query_dfs, ignore_index=True)

    def _process_per_query_statistics(
        self, per_query_df: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        interpolated_cumulative_recall = get_interpolated_cumulative_recall(per_query_df, max_n_candidates=50_000)
        interpolated_wasted_effort = get_interpolated_wasted_effort(per_query_df)
        level_budget_allocation = get_budget_allocation_across_levels(per_query_df)

        return interpolated_cumulative_recall, interpolated_wasted_effort, level_budget_allocation

    def _get_found_neighbors_locations(self, batches: list[ExperimentBatch]) -> pd.DataFrame:
        ground_truth_location_dfs = []
        found_neighbors_masks = []

        for batch in batches:
            assert len(batch.found_neighbors) == 1

            ground_truth_location_dfs.append(batch.ground_truth_locations.to_dataframe())
            found_neighbors_mask = batch.found_neighbors[0].to_dataframe()
            found_neighbors_mask['hue'] = batch.experiment.string_identifier
            found_neighbors_masks.append(found_neighbors_mask)

        found_neighbors_locations_dfs = []

        for gt_loc_df, fn_mask_df in zip(ground_truth_location_dfs, found_neighbors_masks, strict=True):
            df = gt_loc_df.copy()
            df['found'] = fn_mask_df['found']
            df['hue'] = fn_mask_df['hue']
            found_neighbors_locations_dfs.append(df)

        return pd.concat(found_neighbors_locations_dfs, ignore_index=True)

    def _get_per_level_count(self, batches: list[ExperimentBatch]) -> pd.DataFrame:
        # ground_truth_location_dfs = []
        # found_neighbors_masks = []

        gt_loc_df = batches[0].ground_truth_locations.to_dataframe()
        df = gt_loc_df.groupby(['query_id', 'level_id']).size().reset_index(name='neighbor_count')
        return (
            df.groupby('query_id').size().reset_index(name='level_count')
        )  # Count how many levels each query has neighbors in

    def _get_compaction_statistics(self, batches: list[ExperimentBatch]) -> pd.DataFrame:
        compaction_statistics_dfs = []
        for batch in batches:
            if SKIP_ORACLE_TIME and batch.experiment.is_oracle():
                continue

            if batch.compaction_statistics is not None:
                compaction_statistics_df = batch.compaction_statistics.copy()
                compaction_statistics_df['hue'] = batch.experiment.string_identifier
                router_score_cols = [
                    'router_score_feature_creation_time',
                    'router_score_model_eval_time',
                    'router_score_bucket_ordering_time',
                    'router_score_bucket_search_time',
                    'router_score_bucket_selection_time',
                    'router_score_bucket_merge_time',
                    'router_score_label_generation_time',
                ]

                compaction_statistics_df['total_router_score_creation_time'] = (
                    compaction_statistics_df.reindex(columns=router_score_cols, fill_value=0).fillna(0).sum(axis=1)
                )
                compaction_statistics_dfs.append(compaction_statistics_df)

        if not compaction_statistics_dfs:
            logger.warning('No compaction statistics found.')
            return pd.DataFrame()

        compaction_statistics = pd.concat(compaction_statistics_dfs, ignore_index=True)
        compaction_statistics_sums = compaction_statistics.groupby('hue', as_index=False).sum()

        # for col in COMPACTION_STATISTICS_TIME_COLUMNS:
        #     if col not in compaction_statistics_sums.columns:
        #         compaction_statistics_sums[col] = 0.0

        return compaction_statistics_sums[
            ~compaction_statistics_sums['hue'].str.contains('oracle', case=False, na=False)
        ]

    def _get_feature_importances(self, batches: list[ExperimentBatch]) -> pd.DataFrame | None:
        feature_importances_dfs = []
        for batch in batches:
            if batch.experiment.is_gbdt_hurdle() or batch.experiment.is_gbdt_reranker():
                continue  # Skip two-stage models
            if batch.gbdt_importance is not None:
                feature_importances_df = batch.gbdt_importance.to_dataframe()
                feature_importances_df['hue'] = batch.experiment.string_identifier
                feature_importances_dfs.append(feature_importances_df)

        if not feature_importances_dfs:
            logger.warning('No feature importances found.')
            return None

        return pd.concat(feature_importances_dfs, ignore_index=True)

    def _get_search_statistics(self, batch_id: int, experiments: list[Experiment]) -> pd.DataFrame:
        search_dfs = []
        for exp in experiments:
            if SKIP_ORACLE_TIME and exp.is_oracle():
                continue

            s_df = exp.search[exp.search['batch'] == batch_id].copy()
            s_df['hue'] = exp.string_identifier
            search_dfs.append(s_df)
        return pd.concat(search_dfs, ignore_index=True)

    def _get_wasted_candidates_per_level(self, batches: list[ExperimentBatch]) -> pd.DataFrame:
        wasted_candidates_dfs = []
        for batch in batches:
            if batch.per_query_statistics is not None:
                per_query_df = batch.per_query_statistics.copy()
                zero_recall_mask = per_query_df['recall'] == 0
                wasted_candidates_df = (
                    per_query_df[zero_recall_mask]
                    .groupby(['query_idx', 'level_idx'])
                    .agg(n_candidates=pd.NamedAgg(column='n_candidates', aggfunc='sum'))
                    .reset_index()[['query_idx', 'level_idx', 'n_candidates']]
                )
                nonwasted_candidates_df = (
                    per_query_df[~zero_recall_mask]
                    .groupby(['query_idx', 'level_idx'])
                    .agg(n_candidates=pd.NamedAgg(column='n_candidates', aggfunc='sum'))
                    .reset_index()[['query_idx', 'level_idx', 'n_candidates']]
                )
                wasted_candidates_df = wasted_candidates_df.merge(
                    nonwasted_candidates_df,
                    on=['query_idx', 'level_idx'],
                    how='outer',
                    suffixes=('_wasted', '_nonwasted'),
                ).fillna(0)
                wasted_candidates_df['hue'] = batch.experiment.string_identifier
                wasted_candidates_dfs.append(wasted_candidates_df)
        if not wasted_candidates_dfs:
            logger.warning('No wasted candidates per level found.')
            return pd.DataFrame()

        return pd.concat(wasted_candidates_dfs, ignore_index=True)

    def analyze_batch(self, batch_id: int, experiments: list[Experiment]) -> ScenarioBatchAnalysis:
        search_statistics = self._get_search_statistics(batch_id, experiments)

        batches = [exp.get_batch(batch_id) for exp in experiments]

        per_query_statistics = self._get_per_query_statistics(batches)
        interpolated_cumulative_recall, interpolated_wasted_effort, level_budget_allocation = (
            self._process_per_query_statistics(per_query_statistics)
        )

        wasted_level_candidates = self._get_wasted_candidates_per_level(batches)

        found_neighbors_locations = self._get_found_neighbors_locations(batches)

        per_level_count = self._get_per_level_count(batches)

        compaction_statistics_sums = self._get_compaction_statistics(batches)

        feature_importances = self._get_feature_importances(batches)

        return ScenarioBatchAnalysis(
            batch_id=batch_id,
            interpolated_cumulative_recall=interpolated_cumulative_recall,
            interpolated_wasted_effort=interpolated_wasted_effort,
            search_statistics=search_statistics,
            found_neighbors_locations=found_neighbors_locations,
            per_level_count=per_level_count,
            wasted_candidates_per_level=wasted_level_candidates,
            level_budget_allocation=level_budget_allocation,
            compaction_statistics=compaction_statistics_sums,
            feature_importances=feature_importances,
        )

    def _get_overview_df(self, search_df: pd.DataFrame, insert_df: pd.DataFrame) -> pd.DataFrame:
        search_df = search_df.copy()

        search_time_columns = [
            'avg_search_time',
            'avg_query_feature_creation_time',
            'avg_model_evaluation_time',
        ]

        msd_mask = insert_df['hue'].astype(str).str.contains('msd', case=False, na=False)
        cols_to_avg = ['avg_query_feature_creation_time', 'avg_model_evaluation_time']

        search_df.loc[msd_mask, cols_to_avg] = search_df[msd_mask].groupby('batch')[cols_to_avg].transform('mean')

        search_df['avg_search_time'] = search_df[search_time_columns].sum(axis=1)
        search_df['QPS'] = 1 / search_df['avg_search_time']

        search_summary = (
            search_df.groupby('hue')
            .agg(
                QPS=pd.NamedAgg(column='QPS', aggfunc='mean'),
                avg_recall=pd.NamedAgg(column='avg_recall', aggfunc='mean'),
            )
            .reset_index()
        )

        insert_df = insert_df.copy()

        router_time_columns = [
            'total_router_feature_creation_time',
            'total_router_score_feature_creation_time',
            'total_router_score_model_eval_time',
            'total_router_score_bucket_ordering_time',
            'total_router_score_bucket_selection_time',
            'total_router_score_bucket_search_time',
            'total_router_score_bucket_merge_time',
            'total_router_score_label_generation_time',
            'total_router_regressor_training_time',
        ]

        mask = insert_df['hue'].astype(str).str.contains('oracle', case=False, na=False)
        mask |= insert_df['hue'].astype(str).str.contains('mdn', case=False, na=False)
        insert_df.loc[mask, ['total_statistics_recalculation_time']] = 0

        mask |= insert_df['hue'].astype(str).str.contains('msd', case=False, na=False)
        insert_df.loc[mask, router_time_columns] = 0

        insert_time_columns = [
            'total_model_training_time',
            *router_time_columns,
            'total_statistics_recalculation_time',
            'total_data_insertion_time',
        ]

        cols_to_avg = ['total_model_training_time', 'total_data_insertion_time']

        exclude_retrained = ~insert_df['hue'].astype(str).str.contains('retrained', case=False, na=False)

        insert_df.loc[exclude_retrained, cols_to_avg] = (
            insert_df[exclude_retrained].groupby('batch')[cols_to_avg].transform('mean')
        )

        insert_df['total_time'] = insert_df[insert_time_columns].sum(axis=1)
        insert_df['IPS'] = insert_df['n_object_operations'] / insert_df['total_time']

        insert_summary = (
            insert_df.groupby('hue')
            .agg(
                IPS=pd.NamedAgg(column='IPS', aggfunc='mean'),
            )
            .reset_index()
        )

        overview_df = search_summary.merge(insert_summary, on='hue')
        # print(overview_df.loc[4])
        overview_df = overview_df[['hue', 'avg_recall', 'QPS', 'IPS']]
        # print(overview_df)

        msd_mask = overview_df['hue'].astype(str).str.contains('msd', case=False, na=False)
        avg_msd_ips = overview_df.loc[msd_mask, 'IPS'].mean()
        overview_df.loc[msd_mask, 'IPS'] = avg_msd_ips

        bucket_gbdt_regressor_mask = (
            overview_df['hue'].astype(str).str.contains('bucket-gbdt-regressor', case=False, na=False)
        )
        avg_bucket_gbdt_regressor_ips = overview_df.loc[bucket_gbdt_regressor_mask, 'IPS'].mean()
        overview_df.loc[bucket_gbdt_regressor_mask, 'IPS'] = avg_bucket_gbdt_regressor_ips

        return overview_df

    def analyze_scenario(
        self, scenario: Scenario, experiments: list[Experiment], interesting_batches: list[int]
    ) -> ScenarioAnalysis:
        logger.info(f'Analyzing scenario: {scenario.label} with {len(experiments)} experiments')

        search_dfs = []
        for exp in experiments:
            s_df = exp.search.copy()
            s_df['hue'] = exp.string_identifier
            search_dfs.append(s_df)
        search_df = pd.concat(search_dfs, ignore_index=True)

        insert_dfs = []
        for exp in experiments:
            i_df = exp.insert.copy()
            i_df['hue'] = exp.string_identifier
            insert_dfs.append(i_df)
        insert_df = pd.concat(insert_dfs, ignore_index=True)

        overview_df = self._get_overview_df(search_df, insert_df)

        batches = {}
        with BatchLoaderContextManager(experiments, interesting_batches) as loaded_experiments:
            for batch_id in interesting_batches:
                batches[batch_id] = self.analyze_batch(batch_id, loaded_experiments)

        return ScenarioAnalysis(
            scenario=scenario,
            search_df=search_df,
            insert_df=insert_df,
            overview_df=overview_df,
            batches=batches,
        )

    def analyze_dataset(self, dataset_name: str, scenarios: list[Scenario]) -> DatasetAnalysis:
        dataset_dir = self.approach_dir / 'data' / dataset_name

        logger.info(f'Analyzing dataset: {dataset_name}')

        dataset_experiments = Experiment.many_from_dir(dataset_dir, load_batches=False)

        logger.info(f'Found {len(dataset_experiments)} experiments for dataset: {dataset_name}')

        scenario_analyses = {}
        for scenario in scenarios:
            scenario_experiments = self.select(dataset_experiments, scenario.matches)

            if not scenario_experiments:
                logger.warning(f'No experiments found for scenario: {scenario.label}')
                continue

            scenario_analyses[scenario] = self.analyze_scenario(
                scenario, scenario_experiments, self.interesting_batches
            )

        return DatasetAnalysis(name=dataset_name, scenarios=scenario_analyses)

    def analyze(self, datasets: list[str], scenarios: list[Scenario]) -> Analysis:
        analysis = {}
        for dataset_name in datasets:
            dataset_dir = self.approach_dir / 'data' / dataset_name
            if not dataset_dir.exists():
                logger.warning(f'Dataset directory does not exist: {dataset_dir}')
                continue

            dataset_analysis = self.analyze_dataset(dataset_name, scenarios)
            analysis[dataset_name] = dataset_analysis

        return Analysis(datasets=analysis)


# Example usage:
if __name__ == '__main__':
    approach_name = 'level_comparison'
    approach_dir = Path('/home/jan/MUNI/diplomka/DynamicLearnedIndex/experiments/results/eval/level comparison')
    interesting_batches = [1, 10]

    analyzer = Analyzer(approach_name, approach_dir, interesting_batches)

    datasets = ['10m']
    scenarios = [
        Scenario(DatasetDistribution.UNIFORM, QueryDistribution.IN_DISTRIBUTION),
        Scenario(DatasetDistribution.UNIFORM, QueryDistribution.OUT_OF_DISTRIBUTION),
        Scenario(DatasetDistribution.TOTAL_SHIFT, QueryDistribution.IN_DISTRIBUTION),
        Scenario(DatasetDistribution.TOTAL_SHIFT, QueryDistribution.OUT_OF_DISTRIBUTION),
    ]

    analysis = analyzer.analyze(datasets, scenarios)

    analysis_dir = approach_dir / 'analysis'
    analysis.save(analysis_dir)
