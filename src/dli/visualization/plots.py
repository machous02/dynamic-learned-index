from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns

"""Helper functions for plotting experiment results."""


def create_lineplot(  # noqa: PLR0913
    df: pd.DataFrame,
    x: str,
    y: str,
    title: str,
    xlabel: str,
    ylabel: str,
    output_path: Path,
    hue: str = 'search_strategy',
    ax=None,  # noqa: ANN001
    markevery: int | None = None,
) -> None:
    """Create and save a line plot using seaborn.

    Args:
        df: DataFrame containing the data
        x: Column name for x-axis
        y: Column name for y-axis
        title: Plot title
        xlabel: X-axis label
        ylabel: Y-axis label
        output_path: Path to save the plot
        hue: Column name for hue (default is 'search_strategy')
        ax: instance of matplotlib label
        markevery: int or None, optional, default is None.

    """
    if hue not in df.columns:
        hue = None

    plt = sns.lineplot(x=x, y=y, hue=hue, data=df, ax=ax, marker='o', markevery=markevery)
    plt.set_title(title)  # type: ignore
    plt.set_xlabel(xlabel)  # type: ignore
    plt.set_ylabel(ylabel)  # type: ignore

    if 'n_new_levels' in df.columns:
        for level in df['n_new_levels'].unique():
            plt.axvline(x=level, color='grey', linestyle='--')

    if ax is None:
        fig = plt.get_figure()
        assert fig
        fig.savefig(output_path)  # type: ignore
        fig.clear()


def create_heatmap(
    array: np.ndarray,
    title: str,
    xlabel: str,
    ylabel: str,
    xtick_labels: list[str],
    ytick_labels: list[str],
    output_path: Path,
) -> None:
    """Create and save a heatmap using seaborn.

    Args:
        array: 2D numpy array to visualize
        title: Plot title
        xlabel: X-axis label
        ylabel: Y-axis label
        xtick_labels: Labels for x-axis ticks
        ytick_labels: Labels for y-axis ticks
        output_path: Path to save the plot

    """
    plt = sns.heatmap(
        array,
        annot=True,
        fmt='.2f',
        cmap='vlag',
        center=0,
        xticklabels=xtick_labels,
        yticklabels=ytick_labels,
        annot_kws={'size': 8},
    )
    plt.set_title(title)
    plt.set_xlabel(xlabel)
    plt.set_ylabel(ylabel)

    fig = plt.get_figure()
    assert fig
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches='tight')  # type: ignore
    fig.clear()


def create_barplot(  # noqa: PLR0913
    df: pd.DataFrame,
    x: str,
    xerr: str | None,
    y: str,
    title: str,
    xlabel: str,
    ylabel: str,
    output_path: Path,
    ax=None,  # noqa: ANN001
) -> None:
    plt = sns.barplot(
        data=df,
        x=x,
        y=y,
        ax=ax,
        errorbar=None,
    )

    if xerr is not None:
        # Add error bars manually
        plt.errorbar(
            df[x],
            np.arange(len(df)),
            xerr=df[xerr],
            fmt='none',
            capsize=3,
        )

    plt.axvline(0, linewidth=1)
    plt.set_xlabel(xlabel)
    plt.set_ylabel(ylabel)
    plt.set_title(title)

    fig = plt.get_figure()
    assert fig
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches='tight')  # type: ignore
    fig.clear()


def create_boxplot(  # noqa: PLR0913
    df: pd.DataFrame,
    x: str,
    y: str,
    title: str,
    xlabel: str,
    ylabel: str,
    output_path: Path,
    hue: str | None = 'search_strategy',
    ax=None,  # noqa: ANN001
) -> None:
    if hue not in df.columns:
        hue = None

    plt = sns.boxplot(
        data=df,
        x=x,
        y=y,
        hue=hue,
        ax=ax,
    )

    plt.set_xlabel(xlabel)
    plt.set_ylabel(ylabel)
    plt.set_title(title)

    fig = plt.get_figure()
    assert fig
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches='tight')  # type: ignore
    fig.clear()


def plot_experiment_results(root_folder: Path) -> None:  # noqa: C901, PLR0912, PLR0915
    search_df = pd.read_csv(root_folder / 'search_df.csv')
    x = 'batch'
    create_lineplot(
        df=search_df,
        x=x,
        y='avg_recall',
        title='Recall across batches',
        xlabel='Batch',
        ylabel='Average recall',
        output_path=root_folder / 'avg_recall.pdf',
        hue='search_strategy',
    )

    create_lineplot(
        df=search_df,
        x=x,
        y='queries_per_second',
        title='Queries per second across batches',
        xlabel='Batch',
        ylabel='Queries per second',
        output_path=root_folder / 'queries_per_second.pdf',
        hue='search_strategy',
    )

    for y in [col for col in search_df.columns if col.startswith('avg_we@')]:
        create_lineplot(
            df=search_df,
            x=x,
            y=y,
            title=f'Wasted Effort (WE) at {y.split("@")[1]}% across batches',
            xlabel='Batch',
            ylabel=f'Average WE at {y.split("@")[1]}%',
            output_path=root_folder / f'{y}.pdf',
            hue='search_strategy',
        )

    for y in [col for col in search_df.columns if col.startswith('avg_mwe@')]:
        create_lineplot(
            df=search_df,
            x=x,
            y=y,
            title=f'Modified Wasted Effort (MWE) at {y.split("@")[1]}% across batches',
            xlabel='Batch',
            ylabel=f'Average MWE at {y.split("@")[1]}%',
            output_path=root_folder / f'{y}.pdf',
            hue='search_strategy',
        )

    for y in [col for col in search_df.columns if col.startswith('avg_iwe@')]:
        create_lineplot(
            df=search_df,
            x=x,
            y=y,
            title=f'Interpolated Wasted Effort (IWE) at {y.split("@")[1]}% across batches',
            xlabel='Batch',
            ylabel=f'Average IWE at {y.split("@")[1]}%',
            output_path=root_folder / f'{y}.pdf',
            hue='search_strategy',
        )

    create_lineplot(
        df=search_df,
        x=x,
        y='avg_auc_we',
        title='Area Under Curve of Wasted Effort (AUC WE) across batches',
        xlabel='Batch',
        ylabel='Average AUC WE',
        output_path=root_folder / 'avg_auc_we.pdf',
        hue='search_strategy',
    )

    for y in [col for col in search_df.columns if col.startswith('avg_rl@')]:
        create_lineplot(
            df=search_df,
            x=x,
            y=y,
            title=f'Recall Loss (RL) at budget {y.split("@")[1]} across batches',
            xlabel='Batch',
            ylabel=f'Average RL at budget {y.split("@")[1]}',
            output_path=root_folder / f'{y}.pdf',
            hue='search_strategy',
        )

    insert_df = pd.read_csv(root_folder / 'build_insert_df.csv')
    create_lineplot(
        df=insert_df,
        x='batch',
        y='total_time',
        title='Insert time across batches',
        xlabel='Batch',
        ylabel='Insert time (s)',
        output_path=root_folder / 'insert_time.pdf',
        hue=None,
    )

    delete_df = pd.read_csv(root_folder / 'build_delete_df.csv')
    create_lineplot(
        df=delete_df,
        x='batch',
        y='total_time',
        title='Delete time across batches',
        xlabel='Batch',
        ylabel='Delete time (s)',
        output_path=root_folder / 'delete_time.pdf',
        hue=None,
    )

    for batch in search_df['batch'].unique():
        batch_folder = root_folder / f'batch_{batch}'
        if not batch_folder.exists():
            continue

        mlp_weights_file = batch_folder / 'mlp_weights.npz'
        if mlp_weights_file.exists():
            with np.load(mlp_weights_file) as mlp_weights:
                no_layers = len(mlp_weights.files)

                feature_names = mlp_weights['feature_names']

                for layer in mlp_weights.files:
                    if not layer.startswith('layer_'):
                        continue

                    layer_index = int(layer.split('_')[1])

                    layer_weights = mlp_weights[layer]
                    xtick_labels = list(range(layer_weights.shape[1]))
                    ytick_labels = list(range(layer_weights.shape[0]))
                    xlabel = f'Outputs to Layer {layer_index + 1}'
                    ylabel = f'Inputs from Layer {layer_index - 1}'

                    if layer_index == 0:
                        # For the first layer, use the feature names as ytick labels
                        ytick_labels = list(feature_names)
                        ylabel = 'Input Features'
                    if layer_index == no_layers - 1:
                        xlabel = 'Model Outputs'

                    create_heatmap(
                        array=layer_weights,
                        title=f'Heatmap of Layer {layer_index} Weights',
                        xlabel=xlabel,
                        ylabel=ylabel,
                        xtick_labels=xtick_labels,
                        ytick_labels=ytick_labels,
                        output_path=batch_folder / f'heatmap_layer_{layer_index}.pdf',
                    )

        layer_0_weights = None
        if mlp_weights_file.exists():
            with np.load(mlp_weights_file) as mlp_weights:
                if 'layer_1' not in mlp_weights.files:  # only one layer with one output
                    layer_0_weights = mlp_weights['layer_0'].squeeze()  # shape (n_features,)

        scaler_file = batch_folder / 'scaler.npz'
        if scaler_file.exists():
            with np.load(scaler_file, allow_pickle=True) as scaler_data:
                feature_names = scaler_data['features']
                mean_values = scaler_data['feature_mean']
                std_values = scaler_data['feature_scale']

            scaler_df = pd.DataFrame(
                {
                    'feature': feature_names,
                    'mean': mean_values,
                    'std': std_values,
                }
            ).sort_values('feature', ascending=True)

            create_heatmap(
                array=scaler_df[['mean', 'std']].to_numpy(),
                title='Scaler Mean and Std for Features',
                xlabel='Statistics',
                ylabel='Features',
                xtick_labels=['Mean', 'Std'],
                ytick_labels=scaler_df['feature'].tolist(),
                output_path=batch_folder / 'scaler_heatmap.pdf',
            )

            if layer_0_weights is not None:
                # Scale the weights of the first layer by the standard deviation of the features
                # Since we concern ourselves with ranking, we can ignore the bias term and focus on the weights.
                transformed_weights = layer_0_weights / std_values
                create_heatmap(
                    array=transformed_weights[:, np.newaxis],  # shape (n_features, 1)
                    title='Transformed Weights of Layer 0 (Scaled by Inverse Feature Std)',
                    xlabel='Outputs to Layer 1',
                    ylabel='Input Features',
                    xtick_labels=['output'],
                    ytick_labels=scaler_df['feature'].tolist(),
                    output_path=batch_folder / 'transformed_layer_0_weights_heatmap.pdf',
                )

        permutation_importance_file = batch_folder / 'permutation_importance.npz'
        if permutation_importance_file.exists():
            with np.load(permutation_importance_file) as perm_importance:
                # Load all arrays directly into a matrix of shape (N, 2)
                data = np.array([perm_importance[k] for k in perm_importance.files])

                importance_df = pd.DataFrame(
                    {
                        'feature': list(perm_importance.files),
                        'importance': data[:, 0],
                        'std': data[:, 1],
                    }
                ).sort_values('importance', ascending=True)

            create_barplot(
                df=importance_df,
                x='importance',
                xerr='std',
                y='feature',
                title='Permutation Feature Importance',
                xlabel='Increase in ranking loss after permutation',
                ylabel='Feature',
                output_path=batch_folder / 'permutation_importance.pdf',
            )

        integrated_gradients_file = batch_folder / 'integrated_gradients.npz'
        if integrated_gradients_file.exists():
            with np.load(integrated_gradients_file) as ig:
                # Process the integrated gradients data
                integrated_gradients = {name: ig[name].item() for name in ig.files}

            df = pd.DataFrame(
                {
                    'feature': list(integrated_gradients.keys()),
                    'importance': list(integrated_gradients.values()),
                }
            ).sort_values('importance', ascending=True)

            create_barplot(
                df=df,
                x='importance',
                xerr=None,
                y='feature',
                title='Integrated Gradients Feature Importance',
                xlabel='Mean absolute attribution',
                ylabel='Feature',
                output_path=batch_folder / 'integrated_gradients.pdf',
            )

        levels = None
        buckets = None
        oracle_n_candidates_df = None
        ground_truth_locations_file = batch_folder / 'ground_truth_locations.npz'
        if ground_truth_locations_file.exists():
            with np.load(ground_truth_locations_file) as gt_locations:
                levels = gt_locations['levels']
                buckets = gt_locations['buckets']
                bucket_sizes = gt_locations['bucket_sizes']

            n_queries, k = levels.shape

            df_temp = pd.DataFrame(
                {
                    'query_idx': np.repeat(np.arange(n_queries), k),
                    'level_idx': levels.ravel(),
                    'bucket_idx': buckets.ravel(),
                    'size': bucket_sizes.ravel(),
                }
            )

            df_unique = df_temp.drop_duplicates(subset=['query_idx', 'level_idx', 'bucket_idx'])

            result_df = (
                df_unique.groupby(['query_idx', 'level_idx'], as_index=False)['size']
                .sum()
                .rename(columns={'size': 'n_candidates'})
            )

            # 4. Add the constant/metadata columns
            result_df['search_strategy'] = 'Oracle'
            # result_df['level_score'] = 0

            # 5. Reorder columns to match the target schema
            oracle_n_candidates_df = result_df[
                [
                    'query_idx',
                    'level_idx',
                    'search_strategy',
                    'n_candidates',
                    # 'level_score',
                ]
            ]

        found = None
        found_neighbors_file = batch_folder / 'found_neighbors.npz'
        if found_neighbors_file.exists():
            with np.load(found_neighbors_file) as found_neighbors:
                found = {search_strategy: found_neighbors[search_strategy] for search_strategy in found_neighbors.files}

        if levels is not None and buckets is not None and found is not None:
            unique_levels = np.unique(levels)

            all_strategies = {'All NNs': np.ones_like(levels, dtype=np.bool), **found}

            # Calculate per-query counts for each strategy and level
            data_frames = []
            for strat_name, strat_mask in all_strategies.items():
                for l in unique_levels:
                    counts = ((levels == l) & strat_mask).sum(axis=1)
                    data_frames.append(
                        pd.DataFrame(
                            {
                                'level': l,
                                'nn_count': counts,
                                'search_strategy': strat_name,
                            }
                        )
                    )

            df = pd.concat(data_frames, ignore_index=True)

            create_boxplot(
                df=df,
                x='level',
                y='nn_count',
                hue='search_strategy',  # Groups boxplots by strategy for each level
                title='Found Ground Truth Neighbors per Query by Level and Strategy',
                xlabel='Level',
                ylabel='Number of NNs per Query',
                output_path=batch_folder / 'ground_truth_neighbors_by_level_and_strategy.pdf',
            )

        per_query_stats_file = batch_folder / 'per_query_statistics.csv'
        if per_query_stats_file.exists():
            per_query_stats_df = pd.read_csv(per_query_stats_file)

            df = per_query_stats_df.groupby(['query_idx', 'level_idx', 'search_strategy'], as_index=False).agg(
                {'n_candidates': 'sum'}  # , 'level_score': 'first'}
            )

            if oracle_n_candidates_df is not None:
                df = pd.concat([oracle_n_candidates_df, df], ignore_index=True)

            create_boxplot(
                df=df,
                x='level_idx',
                y='n_candidates',
                hue='search_strategy',
                title='Number of Candidates per Query by Level and Strategy',
                xlabel='Level',
                ylabel='Number of Candidates',
                output_path=batch_folder / 'candidates_per_query_by_level_and_strategy.pdf',
            )

            # --- Interpolated Cumulative Recall Plot ---
            df = per_query_stats_df.copy()
            df['cum_recall'] = df.groupby(['query_idx', 'search_strategy'])['recall'].cumsum()

            # 1. Define a uniform grid of cumulative candidate values
            max_candidates = df['cumulated_n_candidates'].max()
            grid_points = 100
            eval_grid = np.linspace(0, max_candidates, grid_points)

            # 2. Function to interpolate a single query's curve onto the uniform grid
            def interpolate_query_curve(group):  # noqa: ANN001, ANN202
                # Ensure 0 baseline point exists so interpolation starts from (0, 0)
                x = np.concatenate(([0], group['cumulated_n_candidates'].to_numpy()))
                y = np.concatenate(([0.0], group['cum_recall'].to_numpy()))

                # Forward-fill / linear interpolation along the candidate grid
                interp_y = np.interp(eval_grid, x, y)  # noqa: B023
                return pd.DataFrame(
                    {'candidate_grid': eval_grid, 'cum_recall': interp_y}  # noqa: B023
                )

            # 3. Apply interpolation per (query_idx, search_strategy) combination
            interpolated_df = df.groupby(['query_idx', 'search_strategy']).apply(interpolate_query_curve).reset_index()

            # 4. Average across queries for each strategy and grid point
            plot_df = interpolated_df.groupby(['search_strategy', 'candidate_grid'], as_index=False)[
                'cum_recall'
            ].mean()

            create_lineplot(
                df=plot_df,
                x='candidate_grid',
                y='cum_recall',
                hue='search_strategy',
                title='Cumulative Recall vs. Cumulative Candidates by Strategy',
                xlabel='Cumulative Number of Candidates',
                ylabel='Cumulative Recall',
                output_path=batch_folder / 'cumulative_recall_vs_candidates_by_strategy.pdf',
                markevery=10,  # Mark every 10th point for clarity
            )


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Plot experiment results.')
    parser.add_argument('root_folder', type=Path, help='Root folder containing experiment results')
    args = parser.parse_args()

    plot_experiment_results(args.root_folder)
