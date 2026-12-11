from pathlib import Path

import pandas as pd
from loguru import logger
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from experiments.experiment_evaluation.xmach3.analysis import (
    Analysis,
    DatasetAnalysis,
    ScenarioBatchAnalysis,
)
from experiments.experiment_evaluation.xmach3.plots import (
    create_barplot,
    create_boxplot,
    create_diverging_bar_plot,
    create_grid_of_plots,
    create_histogram,
    create_lineplot,
    create_stacked_barplot,
    save_plot,
)

SEARCH_STATISTICS_TIME_COLUMNS = [
    'avg_query_feature_creation_time',
    'avg_model_evaluation_time',
    'avg_bucket_selection_time',
    'avg_search_time',
]

TIME_COLUMN_READABLE_NAMES = {
    'regressor_training_time': 'Model Training',
    'router_feature_creation_time': 'Feature Extraction',
    'router_score_feature_creation_time': 'Target Score Feature Creation',
    'router_score_model_eval_time': 'Target Score Model Evaluation',
    'router_score_bucket_ordering_time': 'Target Score Bucket Ordering',
    'router_score_bucket_search_time': 'Target Score Bucket Search',
    'router_score_bucket_merge_time': 'Target Score Bucket Merge',
    'router_score_label_generation_time': 'Target Score Label Generation',
    'total_router_score_creation_time': 'Target Score Creation',
    'total_statistics_recalculation_time': 'Statistics Recalculation',
    'total_model_training_time': 'Total Model Training',
    'router_score_creation_time': 'Target Score Creation',
    'new_level_alloction_time': 'New Level Allocation',
    'avg_query_feature_creation_time': 'Feature Extraction',
    'avg_model_evaluation_time': 'Scorer Evaluation',
    'avg_bucket_selection_time': 'Candidate Bucket Selection',
    'avg_search_time': 'Exhaustive Bucket Search',
}

HUE_MAPPING = {
    'level-mlp-regressor': 'MLP Regressor',
    'level-linear-regressor': 'Linear Regressor',
    'level-gbdt-regressor': 'GBDT Regressor',
    'level-oracle': 'Level Oracle',
    'bucket-oracle': 'Oracle',
    'mdn': 'MDN',
    'bucket-gbdt-regressor': 'Direct Regressor',
    'bucket-gbdt-ranker': 'Direct Ranker',
    'bucket-gbdt-hurdle': 'Hurdle Regressor',
    'bucket-gbdt-reranker': 'Nonzero Reranker',
    'mdn-retrained': 'MDN Retrained',
    'msd (alpha=0.0)': 'MSD (α=0)',  # noqa: RUF001
    'msd (alpha=0.001)': 'MSD (α=0.001)',  # noqa: RUF001
    'msd (alpha=0.01)': 'MSD (α=0.01)',  # noqa: RUF001
    'msd (alpha=0.1)': 'MSD (α=0.1)',  # noqa: RUF001
    'msd (alpha=0.3)': 'MSD (α=0.3)',  # noqa: RUF001
    'msd (alpha=0.5)': 'MSD (α=0.5)',  # noqa: RUF001
    'msd (alpha=0.7)': 'MSD (α=0.7)',  # noqa: RUF001
    'bucket-gbdt-regressor (recall_target=0.8)': 'Direct Regressor (ρ=0.8)',  # noqa: RUF001
    'bucket-gbdt-regressor (recall_target=0.9)': 'Direct Regressor (ρ=0.9)',  # noqa: RUF001
}

DATASET_NAME_MAPPING = {
    '10m': 'LAION5B-10M',
    '100m': 'LAION5B-100M',
    'deep1b': 'Deep1B',
    'vibe_imagenet': 'VIBE-ImageNet',
    'vibe_llama': 'VIBE-LLaMA',
}


COMPACTION_OVERHEAD_TIME_COLUMNS = [
    'regressor_training_time',
    'router_feature_creation_time',
    'router_score_creation_time',
    'total_statistics_recalculation_time',
]

COMPACTION_STATISTICS_TIME_COLUMNS = [
    'total_model_training_time',
    'regressor_training_time',
    'router_feature_creation_time',
    'router_score_creation_time',
    'total_statistics_recalculation_time',
    'new_level_alloction_time',
]

ylabel = 'Model Family'
# PLOT_COSTS_GAINS = True
PLOT_COSTS_GAINS = False
PLOT_WASTED_CANDIDATES_PER_LEVEL = False


class Plotter:
    n_cols: int
    figsize: tuple[int, int]
    output_dir: Path

    def __init__(self, n_cols: int, figsize: tuple[int, int], output_dir: Path) -> None:
        self.n_cols = n_cols
        self.figsize = figsize
        self.output_dir = output_dir

    # ONE PER DATASET

    def _plot_avg_recall_per_batch(
        self, search_dfs: list[pd.DataFrame], scenario_names: list[str], dataset_name: str
    ) -> None:
        fig, _ = create_grid_of_plots(
            items=list(search_dfs),
            plot_func=create_scenario_avg_recall_batch_lineplot,
            # title=f'Average Recall per Batch for the {DATASET_NAME_MAPPING.get(dataset_name, dataset_name)} Dataset',
            titles=list(scenario_names),
            figsize=self.figsize,
            n_cols=self.n_cols,
        )
        output_path = self.output_dir / dataset_name / 'avg_recall_per_batch.svg'
        save_plot(fig, output_path)

    def _preprocess_costs_gains_df(self, df: pd.DataFrame, baseline_hue: str = 'MDN') -> pd.DataFrame:
        baseline_rows = df.loc[df['hue'] == baseline_hue, ['avg_recall', 'QPS', 'IPS']]
        if baseline_rows.empty:
            raise ValueError(f"Baseline '{baseline_hue}' not found in 'hue' column.")

        baseline = baseline_rows.iloc[0]

        processed = df.loc[df['hue'] != baseline_hue].copy()

        select_only_hues = [
            'MDN Retrained',
            # 'GBDT Regressor',
            # 'MSD (α=0.01)',  # noqa: RUF003
            'Direct Regressor',
            'Direct Regressor (ρ=0.8)',  # noqa: RUF001
            'Direct Regressor (ρ=0.9)',  # noqa: RUF001
            'Nonzero Reranker',
        ]

        processed = processed[processed['hue'].isin(select_only_hues)].sort_values(
            by='hue', key=lambda x: x.map({hue: idx for idx, hue in enumerate(select_only_hues)})
        )

        # Recall in percentage points (pp);
        processed['recall_pp'] = processed['avg_recall'] - baseline['avg_recall']
        # Keep relative % for bar length, or use recall_pp if you prefer bar length = pp
        processed['avg_recall'] = (processed['avg_recall'] / baseline['avg_recall'] - 1.0) * 100.0
        for metric in ('QPS', 'IPS'):
            processed[metric] = (processed[metric] / baseline[metric] - 1.0) * 100.0

        processed['hue'] = processed['hue'].map(
            lambda x: x.replace(' ', '\n')
        )  # Replace spaces with newlines for better readability in the plot

        return processed

    def _plot_costs_gains_against_baseline(
        self, costs_gains_dfs: list[pd.DataFrame], scenario_names: list[str], dataset_name: str
    ) -> None:
        preprocessed_dfs = [self._preprocess_costs_gains_df(df) for df in costs_gains_dfs]

        hue_col = 'hue'
        if preprocessed_dfs:
            # Compute mean IPS per hue across all scenarios, then map back to each df
            combined = pd.concat(
                [df[[hue_col, 'IPS']] for df in preprocessed_dfs],
                ignore_index=True,
            )
            mean_ips_by_hue = combined.groupby(hue_col, as_index=True)['IPS'].mean()

            preprocessed_dfs = [df.assign(IPS=df[hue_col].map(mean_ips_by_hue)) for df in preprocessed_dfs]

        fig, _ = create_grid_of_plots(
            items=preprocessed_dfs,
            plot_func=create_scenario_costs_gains_against_baseline_stacked_barplot,
            # title='Recall and Cost Against MDN Baseline',
            titles=list(scenario_names),
            figsize=self.figsize,
            n_cols=self.n_cols,
            legend_labels={
                'Recall': 'Recall (%, label pp)',
                'QPS': 'QPS (%)',
                'IPS': 'IPS (%)',
            },
        )
        output_path = self.output_dir / dataset_name / 'costs_gains_against_baseline.svg'
        save_plot(fig, output_path)

    # ONE PER BATCH

    def _plot_cumulative_recall_per_candidates(
        self, recall_dfs: list[pd.DataFrame], scenario_names: list[str], dataset_name: str, batch_id: int
    ) -> None:
        fig, _ = create_grid_of_plots(
            items=list(recall_dfs),
            plot_func=create_scenario_recall_lineplot,
            titles=list(scenario_names),
            figsize=self.figsize,
            n_cols=self.n_cols,
        )
        output_path = self.output_dir / dataset_name / f'batch_{batch_id}' / 'cumulative_recall_per_candidates.svg'
        save_plot(fig, output_path)

    def _plot_compaction_statistics_per_batch(
        self, compaction_statistics_dfs: list[pd.DataFrame], scenario_names: list[str], dataset_name: str, batch_id: int
    ) -> None:
        fig, _ = create_grid_of_plots(
            items=list(compaction_statistics_dfs),
            plot_func=create_scenario_compaction_statistics_stacked_barplot,
            titles=list(scenario_names),
            figsize=self.figsize,
            n_cols=self.n_cols,
        )
        output_path = self.output_dir / dataset_name / f'batch_{batch_id}' / 'compaction_statistics.svg'
        save_plot(fig, output_path)

    def _plot_compaction_overhead_per_batch(
        self, compaction_statistics_dfs: list[pd.DataFrame], scenario_names: list[str], dataset_name: str, batch_id: int
    ) -> None:
        fig, _ = create_grid_of_plots(
            items=list(compaction_statistics_dfs),
            plot_func=create_scenario_compaction_overhead_stacked_barplot,
            titles=list(scenario_names),
            figsize=self.figsize,
            n_cols=self.n_cols,
        )
        output_path = self.output_dir / dataset_name / f'batch_{batch_id}' / 'compaction_overhead.svg'
        save_plot(fig, output_path)

    def _plot_search_statistics_per_batch(
        self, search_statistics_dfs: list[pd.DataFrame], scenario_names: list[str], dataset_name: str, batch_id: int
    ) -> None:
        fig, _ = create_grid_of_plots(
            items=list(search_statistics_dfs),
            plot_func=create_scenario_search_statistics_stacked_barplot,
            titles=list(scenario_names),
            figsize=self.figsize,
            n_cols=self.n_cols,
        )
        output_path = self.output_dir / dataset_name / f'batch_{batch_id}' / 'search_statistics.svg'
        save_plot(fig, output_path)

    def _plot_feature_importances_per_batch(
        self, feature_importances_dfs: list[pd.DataFrame], scenario_names: list[str], dataset_name: str, batch_id: int
    ) -> None:
        fig, _ = create_grid_of_plots(
            items=list(feature_importances_dfs),
            plot_func=create_scenario_feature_importances_split_barplot,
            titles=list(scenario_names),
            figsize=self.figsize,
            n_cols=self.n_cols,
        )
        output_path = self.output_dir / dataset_name / f'batch_{batch_id}' / 'feature_importances_split.svg'
        save_plot(fig, output_path)

        fig, _ = create_grid_of_plots(
            items=list(feature_importances_dfs),
            plot_func=create_scenario_feature_importances_gain_barplot,
            titles=list(scenario_names),
            figsize=self.figsize,
            n_cols=self.n_cols,
        )
        output_path = self.output_dir / dataset_name / f'batch_{batch_id}' / 'feature_importances_gain.svg'
        save_plot(fig, output_path)

    def _plot_wasted_effort_per_batch(
        self, wasted_effort_dfs: list[pd.DataFrame], scenario_names: list[str], dataset_name: str, batch_id: int
    ) -> None:
        wasted_effort_dfs = [
            df[~df['hue'].str.contains('oracle', case=False, na=False)] for df in wasted_effort_dfs if df is not None
        ]
        fig, _ = create_grid_of_plots(
            items=list(wasted_effort_dfs),
            plot_func=create_scenario_wasted_effort_lineplot,
            titles=list(scenario_names),
            figsize=self.figsize,
            n_cols=self.n_cols,
        )
        output_path = self.output_dir / dataset_name / f'batch_{batch_id}' / 'wasted_effort.svg'
        save_plot(fig, output_path)

    def _plot_per_level_count_histogram(
        self, per_level_count_dfs: list[pd.DataFrame], scenario_names: list[str], dataset_name: str, batch_id: int
    ) -> None:
        fig, _ = create_grid_of_plots(
            items=list(per_level_count_dfs),
            plot_func=create_scenario_per_level_count_histogram,
            titles=list(scenario_names),
            figsize=self.figsize,
            n_cols=self.n_cols,
        )
        output_path = self.output_dir / dataset_name / f'batch_{batch_id}' / 'per_level_count_histogram.svg'
        save_plot(fig, output_path)

    def _plot_per_level_wasted_candidates_histogram(
        self,
        per_level_wasted_candidates_dfs: list[pd.DataFrame],
        scenario_names: list[str],
        dataset_name: str,
        batch_id: int,
    ) -> None:
        print(per_level_wasted_candidates_dfs[0].head())
        aggregated_dfs = [
            df.groupby(['level_idx', 'hue'], as_index=False)
            .agg(
                n_candidates_wasted=pd.NamedAgg(column='n_candidates_wasted', aggfunc='sum'),
                n_candidates_nonwasted=pd.NamedAgg(column='n_candidates_nonwasted', aggfunc='sum'),
            )
            .reset_index()[['level_idx', 'hue', 'n_candidates_wasted', 'n_candidates_nonwasted']]
            for df in per_level_wasted_candidates_dfs
        ]

        for df in aggregated_dfs:
            df['hue'] = df['hue'].map(HUE_MAPPING).fillna(df['hue'])
        fig, _ = create_grid_of_plots(
            items=aggregated_dfs,
            plot_func=create_scenario_per_level_wasted_candidates_histogram,
            titles=list(scenario_names),
            figsize=self.figsize,
            n_cols=self.n_cols,
        )
        output_path = self.output_dir / dataset_name / f'batch_{batch_id}' / 'per_level_wasted_candidates_histogram.svg'
        save_plot(fig, output_path)

    def _plot_level_budget_allocation(
        self,
        level_budget_allocation_dfs: list[pd.DataFrame],
        scenario_names: list[str],
        dataset_name: str,
        batch_id: int,
    ) -> None:
        fig, _ = create_grid_of_plots(
            items=list(level_budget_allocation_dfs),
            plot_func=create_scenario_level_budget_allocation_boxplot,
            titles=list(scenario_names),
            figsize=self.figsize,
            n_cols=self.n_cols,
        )
        output_path = self.output_dir / dataset_name / f'batch_{batch_id}' / 'level_budget_allocation_histogram.svg'
        save_plot(fig, output_path)

    def plot_scenario_batch_analysis(  # noqa: C901
        self, dataset_dir: Path, batch_id: int, scenario_names: list[str], scenario_batches: list[ScenarioBatchAnalysis]
    ) -> None:
        logger.info(f'Plotting scenario batch analysis for batch {batch_id}...')

        batch_dir = dataset_dir / f'batch_{batch_id}'
        batch_dir.mkdir(parents=True, exist_ok=True)

        recall_dfs = [scenario_batch.interpolated_cumulative_recall for scenario_batch in scenario_batches]

        if all(df is not None for df in recall_dfs):
            for df in recall_dfs:
                df['hue'] = df['hue'].map(HUE_MAPPING).fillna(df['hue'])
            self._plot_cumulative_recall_per_candidates(recall_dfs, scenario_names, dataset_dir.name, batch_id)

        compaction_statistics_dfs = [scenario_batch.compaction_statistics for scenario_batch in scenario_batches]

        if all(df is not None for df in compaction_statistics_dfs):
            self._plot_compaction_statistics_per_batch(
                compaction_statistics_dfs, scenario_names, dataset_dir.name, batch_id
            )

            self._plot_compaction_overhead_per_batch(
                compaction_statistics_dfs, scenario_names, dataset_dir.name, batch_id
            )

            for scenario, df in zip(scenario_names, compaction_statistics_dfs, strict=True):
                df['hue'] = df['hue'].map(HUE_MAPPING).fillna(df['hue'])
                fig = plt.figure(figsize=self.figsize)
                ax = fig.add_subplot(111)
                fig, _ = create_scenario_compaction_statistics_stacked_barplot(
                    item=df,
                    ax=ax,
                    title=f'Compaction Statistics for Batch {batch_id} of the '
                    f'{DATASET_NAME_MAPPING.get(dataset_dir.name, dataset_dir.name)} Dataset',
                )
                output_path = batch_dir / f'compaction_statistics_{scenario}.svg'
                save_plot(fig, output_path)

                fig = plt.figure(figsize=self.figsize)
                ax = fig.add_subplot(111)
                fig, _ = create_scenario_compaction_overhead_stacked_barplot(
                    item=df,
                    ax=None,
                )
                output_path = batch_dir / f'compaction_overhead_{scenario}.svg'
                save_plot(fig, output_path)

        search_statistics_dfs = [scenario_batch.search_statistics for scenario_batch in scenario_batches]

        if all(df is not None for df in search_statistics_dfs):
            self._plot_search_statistics_per_batch(search_statistics_dfs, scenario_names, dataset_dir.name, batch_id)

            for scenario, df in zip(scenario_names, search_statistics_dfs, strict=True):
                df['hue'] = df['hue'].map(HUE_MAPPING).fillna(df['hue'])
                fig, _ = create_scenario_search_statistics_stacked_barplot(
                    item=df,
                    ax=None,
                )
                output_path = batch_dir / f'search_statistics_{scenario}.svg'
                save_plot(fig, output_path)

        feature_importances_dfs = [scenario_batch.feature_importances for scenario_batch in scenario_batches]

        if all(df is not None for df in feature_importances_dfs):
            self._plot_feature_importances_per_batch(
                feature_importances_dfs, scenario_names, dataset_dir.name, batch_id
            )

        wasted_effort_dfs = [scenario_batch.interpolated_wasted_effort for scenario_batch in scenario_batches]

        if all(df is not None for df in wasted_effort_dfs):
            self._plot_wasted_effort_per_batch(wasted_effort_dfs, scenario_names, dataset_dir.name, batch_id)

        per_level_count_dfs = [scenario_batch.per_level_count for scenario_batch in scenario_batches]

        if all(df is not None for df in per_level_count_dfs):
            self._plot_per_level_count_histogram(per_level_count_dfs, scenario_names, dataset_dir.name, batch_id)

        per_level_wasted_candidates_dfs = [
            scenario_batch.wasted_candidates_per_level for scenario_batch in scenario_batches
        ]

        if PLOT_WASTED_CANDIDATES_PER_LEVEL and all(df is not None for df in per_level_wasted_candidates_dfs):
            self._plot_per_level_wasted_candidates_histogram(
                per_level_wasted_candidates_dfs, scenario_names, dataset_dir.name, batch_id
            )

    def plot_dataset_analysis(self, analysis: DatasetAnalysis) -> None:
        logger.info(f'Plotting dataset analysis for {analysis.name} dataset...')

        dataset_path = self.output_dir / analysis.name
        dataset_path.mkdir(parents=True, exist_ok=True)

        scenarios, scenario_analyses = zip(*sorted(analysis.scenarios.items(), key=lambda x: x[0]), strict=True)
        scenario_names = [scenario.label for scenario in scenarios]
        search_dfs = [scenario_analysis.search_df for scenario_analysis in scenario_analyses]

        for search_df in search_dfs:
            search_df['hue'] = search_df['hue'].map(HUE_MAPPING).fillna(search_df['hue'])

        self._plot_avg_recall_per_batch(search_dfs, scenario_names, analysis.name)

        overview_dfs = [scenario_analysis.overview_df for scenario_analysis in scenario_analyses]

        for overview_df in overview_dfs:
            overview_df['hue'] = overview_df['hue'].map(HUE_MAPPING).fillna(overview_df['hue'])

        if PLOT_COSTS_GAINS:
            self._plot_costs_gains_against_baseline(overview_dfs, scenario_names, analysis.name)

        batch_ids: list[int] = sorted(scenario_analyses[0].batches.keys())

        for batch_id in batch_ids:
            scenario_batches = [scenario_analysis.batches[batch_id] for scenario_analysis in scenario_analyses]
            self.plot_scenario_batch_analysis(dataset_path, batch_id, scenario_names, scenario_batches)

    def plot(self, analysis: Analysis) -> None:
        for dataset_analysis in analysis.datasets.values():
            self.plot_dataset_analysis(dataset_analysis)


def create_scenario_avg_recall_batch_lineplot(item: pd.DataFrame, ax: Axes, title: str) -> tuple[Figure, Axes]:
    return create_lineplot(
        df=item,
        x='batch',
        y='avg_recall',
        hue='hue',
        title=title,
        xlabel='Batch ID',
        ylabel='Average Recall',
        ax=ax,
    )


def create_scenario_recall_lineplot(item: pd.DataFrame, ax: Axes, title: str) -> tuple[Figure, Axes]:
    return create_lineplot(
        df=item,
        x='candidate_grid',
        y='cum_recall',
        hue='hue',
        title=title,
        xlabel='Number of Candidates',
        ylabel='Cumulative Recall',
        ax=ax,
        marker=None,
        # markevery=10,
    )


def create_scenario_compaction_statistics_stacked_barplot(
    item: pd.DataFrame, ax: Axes, title: str
) -> tuple[Figure, Axes]:
    return create_stacked_barplot(
        df=item,
        x='hue',
        feature_cols=COMPACTION_STATISTICS_TIME_COLUMNS,
        feature_col_labels=[TIME_COLUMN_READABLE_NAMES[col] for col in COMPACTION_OVERHEAD_TIME_COLUMNS],
        title=title,
        ylabel=ylabel,
        xlabel='Time (s)',
        ax=ax,
    )


def create_scenario_compaction_overhead_stacked_barplot(
    item: pd.DataFrame, ax: Axes, title: str | None = None
) -> tuple[Figure, Axes]:
    return create_stacked_barplot(
        df=item,
        x='hue',
        feature_cols=COMPACTION_OVERHEAD_TIME_COLUMNS,
        feature_col_labels=[TIME_COLUMN_READABLE_NAMES[col] for col in COMPACTION_OVERHEAD_TIME_COLUMNS],
        title=title,
        ylabel=ylabel,
        xlabel='Time (s)',
        ax=ax,
    )


def create_scenario_search_statistics_stacked_barplot(
    item: pd.DataFrame, ax: Axes, title: str | None = None
) -> tuple[Figure, Axes]:
    return create_stacked_barplot(
        df=item,
        x='hue',
        feature_cols=SEARCH_STATISTICS_TIME_COLUMNS,
        feature_col_labels=[TIME_COLUMN_READABLE_NAMES[col] for col in SEARCH_STATISTICS_TIME_COLUMNS],
        title=title,
        ylabel=ylabel,
        xlabel='Time (s)',
        ax=ax,
        palette_start=8,
    )


def create_scenario_feature_importances_split_barplot(item: pd.DataFrame, ax: Axes, title: str) -> tuple[Figure, Axes]:
    return create_barplot(
        df=item,
        x='split',
        y='feature',
        title=title,
        xlabel='Split Importance',
        ylabel='Feature',
        hue='hue',
        ax=ax,
    )


def create_scenario_feature_importances_gain_barplot(item: pd.DataFrame, ax: Axes, title: str) -> tuple[Figure, Axes]:
    return create_barplot(
        df=item,
        x='gain',
        y='feature',
        title=title,
        xlabel='Gain Importance',
        ylabel='Feature',
        hue='hue',
        ax=ax,
        x_scale='log',
    )


def create_scenario_wasted_effort_lineplot(item: pd.DataFrame, ax: Axes, title: str) -> tuple[Figure, Axes]:
    return create_lineplot(
        df=item,
        x='recall_target',
        y='wasted_effort',
        hue='hue',
        title=title,
        xlabel='Recall Target',
        ylabel='Wasted Effort',
        ax=ax,
    )


def create_scenario_per_level_count_histogram(item: pd.DataFrame, ax: Axes, title: str) -> tuple[Figure, Axes]:
    return create_histogram(
        df=item,
        x='level_count',
        title=title,
        xlabel='NNs spread across how many levels?',
        ylabel='Frequency',
        ax=ax,
        discrete=True,
    )


def create_scenario_per_level_wasted_candidates_histogram(
    item: pd.DataFrame, ax: Axes, title: str
) -> tuple[Figure, Axes]:
    return create_stacked_barplot(
        df=item,
        x='level_idx',
        feature_cols=['n_candidates_wasted', 'n_candidates_nonwasted'],
        feature_col_labels=['Wasted', 'Not Wasted'],
        hue='hue',
        title=title,
        xlabel='Level',
        ylabel='Total Candidate Budget Used',
        ax=ax,
        orientation='vertical',
    )


def create_scenario_costs_gains_against_baseline_stacked_barplot(
    item: pd.DataFrame, ax: Axes, title: str
) -> tuple[Figure, Axes]:
    melted = item.melt(
        id_vars=['hue', 'recall_pp'],
        value_vars=['avg_recall', 'QPS', 'IPS'],
        var_name='metric',
        value_name='pct_change',
    )
    melted['metric'] = melted['metric'].replace({'avg_recall': 'Recall'})

    _, ax = create_diverging_bar_plot(
        df=melted,
        x='pct_change',
        y='hue',
        hue='metric',
        title=title,
        xlabel='Relative change vs. MDN baseline',
        ylabel='Strategy',
        ax=ax,
        legend_labels={
            'Recall': 'Recall (pp)',
            'QPS': 'QPS (%)',
            'IPS': 'IPS (%)',
        },
    )

    ax.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)
    ax.grid(axis='x', visible=False)
    ax.title.set_fontsize(11.5)

    containers = ax.containers  # ordered by hue (metric): [Avg. Recall, QPS, IPS]
    for idx, container in enumerate(containers):
        metric_name = ['Recall', 'QPS', 'IPS'][idx] if len(containers) == 3 else None  # noqa: PLR2004
        for bar_idx, bar in enumerate(container):
            val = bar.get_width()
            if pd.isna(val) or val == 0:
                continue
            if metric_name == 'Recall':
                pp_val = item.iloc[bar_idx]['recall_pp']
                label = f'{pp_val:+.1f} pp'
            else:
                label = f'{val:+.1f}%'

            offset = 1.5 if val >= 0 else -1.5
            ha = 'left' if val >= 0 else 'right'
            ax.text(
                val + offset,
                bar.get_y() + bar.get_height() / 2,
                label,
                va='center',
                ha=ha,
                fontsize=10,
            )

    # Generous padding on both sides so labels like "+19.4 pp" stay well inside the frame
    x_min, x_max = ax.get_xlim()
    span = x_max - x_min
    ax.set_xlim(min(x_min, -10.0) - span * 0.14, max(x_max, 10.0) + span * 0.25)

    fig = ax.get_figure()
    assert isinstance(fig, Figure)
    return fig, ax


# Example usage:
if __name__ == '__main__':
    # Load the analysis from a directory
    analysis_dir = Path(
        '/home/jan/MUNI/diplomka/DynamicLearnedIndex/experiments/results/eval/level comparison/analysis'
    )
    analysis = Analysis.load(analysis_dir)

    output_dir = Path('/home/jan/MUNI/diplomka/DynamicLearnedIndex/experiments/results/eval/level comparison/plots')
    # Create a Plotter instance
    plotter = Plotter(n_cols=2, figsize=(12, 8), output_dir=output_dir)  # Replace with your actual path

    # Generate plots for the analysis
    plotter.plot(analysis)


def create_scenario_level_budget_allocation_boxplot(item: pd.DataFrame, ax: Axes, title: str) -> tuple[Figure, Axes]:
    return create_boxplot(
        df=item,
        x='level_idx',
        y='n_candidates',
        hue='hue',
        title=title,
        xlabel='Level ID',
        ylabel='Candidate budget allocated',
        ax=ax,
    )
