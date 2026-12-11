import numpy as np
import pandas as pd


def get_interpolated_cumulative_recall(df: pd.DataFrame, max_n_candidates: int | None = None) -> pd.DataFrame:
    """Given a DataFrame with per-query recall values, compute the interpolated cumulative recall.

    Args:
        df (pd.DataFrame): DataFrame containing per-query recall values.
        max_n_candidates (int, optional): Maximum number of candidates to consider for interpolation.
                                           If None, it will be inferred from the data.

    Returns:
        pd.DataFrame: DataFrame containing query IDs and their corresponding cumulative recall values.

    """
    df = df.copy()
    df['cum_recall'] = df.groupby(['query_idx', 'hue'])['recall'].cumsum()

    if max_n_candidates is None:
        max_n_candidates = int(df['cumulated_n_candidates'].max())

    # 1. Define a uniform grid of cumulative candidate values
    grid_points = 50
    eval_grid = np.linspace(0, max_n_candidates, grid_points)

    # 2. Function to interpolate a single query's curve onto the uniform grid
    def interpolate_query_curve(group):  # noqa: ANN001, ANN202
        # Ensure 0 baseline point exists so interpolation starts from (0, 0)
        x = np.concatenate(([0], group['cumulated_n_candidates'].to_numpy()))
        y = np.concatenate(([0.0], group['cum_recall'].to_numpy()))

        # Forward-fill / linear interpolation along the candidate grid
        interp_y = np.interp(eval_grid, x, y)
        return pd.DataFrame({'candidate_grid': eval_grid, 'cum_recall': interp_y})

    # 3. Apply interpolation per (query_idx, hue) combination
    interpolated_df = df.groupby(['query_idx', 'hue']).apply(interpolate_query_curve).reset_index()

    # 4. Average across queries for each strategy and grid point
    plot_df = interpolated_df.groupby(['hue', 'candidate_grid'], as_index=False)['cum_recall'].mean()

    plot_df['cum_recall'] = plot_df['cum_recall'] * 100  # Convert to percentage

    return plot_df


def get_interpolated_cumulative_recall_oracle_ratio(
    df: pd.DataFrame, max_n_candidates: int | None = None
) -> pd.DataFrame:
    """Given a DataFrame with per-query recall values, compute the interpolated cumulative recall.

    divided by the oracle cumulative recall (ordered by NN density: recall / cumulated_n_candidates).

    Args:
        df (pd.DataFrame): DataFrame containing per-query recall values.
        max_n_candidates (int, optional): Maximum number of candidates to consider for interpolation.
                                           If None, it will be inferred from the data.

    Returns:
        pd.DataFrame: DataFrame containing hue, candidate grid points, and their corresponding
                      oracle-normalized cumulative recall ratios.

    """
    df = df.copy()

    # Compute cumulative recall per query and hue
    df['cum_recall'] = df.groupby(['query_idx', 'hue'])['recall'].cumsum()

    # Define NN density for oracle ordering: recall / n_candidates
    # Avoid division by zero by replacing 0 with NaN or a small epsilon
    df['density'] = df['recall'] / df['n_candidates'].replace(0, np.nan)
    df['density'] = df['density'].fillna(0)

    if max_n_candidates is None:
        max_n_candidates = int(df['cumulated_n_candidates'].max())

    # 1. Define a uniform grid of cumulative candidate values
    grid_points = 50
    eval_grid = np.linspace(0, max_n_candidates, grid_points)

    # 2. Compute the Oracle curve for each query (independent of hue, based on optimal density ordering)
    # We group by query_idx to find the theoretical upper bound per query.
    oracle_dfs = []
    for query_idx, group in df.groupby('query_idx'):
        # Take unique candidate points for this query to form the oracle pool
        q_unique = group.drop_duplicates(subset=['cumulated_n_candidates']).sort_values(by='density', ascending=False)

        # Calculate optimal incremental and cumulative steps for the oracle
        x_base = q_unique['cumulated_n_candidates'].to_numpy()
        y_base = q_unique['recall'].to_numpy()

        # Optimal cumulative recall for this query
        opt_cum_recall = np.cumsum(y_base)

        # Ensure 0 baseline point exists
        x_oracle = np.concatenate(([0], x_base))
        y_oracle = np.concatenate(([0.0], opt_cum_recall))

        # Interpolate oracle onto the eval grid
        interp_oracle_y = np.interp(eval_grid, x_oracle, y_oracle)

        oracle_dfs.append(
            pd.DataFrame({'query_idx': query_idx, 'candidate_grid': eval_grid, 'oracle_cum_recall': interp_oracle_y})
        )

    oracle_df = pd.concat(oracle_dfs, ignore_index=True)

    # 3. Function to interpolate a single query-hue curve onto the uniform grid
    def interpolate_query_curve(group):  # noqa: ANN001, ANN202
        x = np.concatenate(([0], group['cumulated_n_candidates'].to_numpy()))
        y = np.concatenate(([0.0], group['cum_recall'].to_numpy()))

        interp_y = np.interp(eval_grid, x, y)
        return pd.DataFrame({'candidate_grid': eval_grid, 'cum_recall': interp_y})

    # 4. Apply interpolation per (query_idx, hue) combination
    interpolated_df = df.groupby(['query_idx', 'hue']).apply(interpolate_query_curve).reset_index(level=[0, 1])

    # 5. Merge method interpolation with the query's oracle curve
    merged_df = pd.merge(interpolated_df, oracle_df, on=['query_idx', 'candidate_grid'])  # noqa: PD015

    # 6. Compute ratio per query (method / oracle), handling potential zero divisions in oracle
    merged_df['recall_ratio'] = np.where(
        merged_df['oracle_cum_recall'] > 0, merged_df['cum_recall'] / merged_df['oracle_cum_recall'], 0.0
    )

    # 7. Average the ratios across queries for each strategy (hue) and grid point
    plot_df = merged_df.groupby(['hue', 'candidate_grid'], as_index=False)['recall_ratio'].mean()

    # Rename column to match expected return schema if needed (or keep as recall_ratio)
    return plot_df.rename(columns={'recall_ratio': 'cum_recall'})


def get_interpolated_wasted_effort(df: pd.DataFrame) -> pd.DataFrame:
    """Given a DataFrame with per-query recall values, compute the interpolated wasted effort.

    Args:
        df (pd.DataFrame): DataFrame containing per-query recall values
                           (expected columns: 'query_idx', 'hue', 'recall', 'n_candidates').
        recall_steps (np.ndarray, optional): Array of recall targets to evaluate.
                                             Defaults to np.linspace(0.0, 1.0, 11).

    Returns:
        pd.DataFrame: DataFrame containing query IDs, hues, recall steps, and their corresponding wasted effort values.

    """
    recall_steps = np.linspace(0.1, 1.0, 10)

    df = df.copy()
    df['density'] = df['n_gt_neighbors'] / df['n_candidates']

    def _compute_group(group):  # noqa: ANN001, ANN202
        group = group.copy()

        # 1. Actual cumulative metrics
        group['cum_recall'] = group['recall'].cumsum()
        group['cum_n_candidates'] = group['n_candidates'].cumsum()

        actual_max_recall = group['cum_recall'].iloc[-1]

        # 2. Ideal cumulative metrics (sorted by recall descending)
        ideal_group = group.sort_values(by='density', ascending=False).reset_index(drop=True)
        ideal_group['cum_recall'] = ideal_group['recall'].cumsum()
        ideal_group['cum_n_candidates'] = ideal_group['n_candidates'].cumsum()

        # Helper to find costs for given recall steps via linear interpolation/steps
        def get_costs_at_steps(g_recall, g_cost, steps):  # noqa: ANN001, ANN202
            # Prepend a zero-point for smooth interpolation starting at (0, 0)
            recalls = np.concatenate([[0.0], g_recall.values])  # noqa: PD011
            costs = np.concatenate([[0.0], g_cost.values])  # noqa: PD011

            # Handle potential duplicate cumulative recall values for np.interp
            _, unique_indices = np.unique(recalls, return_index=True)
            recalls = recalls[unique_indices]
            costs = costs[unique_indices]

            # Interpolate candidate cost at each step
            max_recall = recalls[-1]
            interpolated_costs = np.interp(steps, recalls, costs, left=0.0, right=costs[-1])

            # If a step exceeds the maximum achievable recall in the group,
            # fall back gracefully to the maximum cost incurred.
            interpolated_costs[steps > max_recall] = costs[-1]
            return interpolated_costs

        actual_costs = get_costs_at_steps(group['cum_recall'], group['cum_n_candidates'], recall_steps)
        ideal_costs = get_costs_at_steps(ideal_group['cum_recall'], ideal_group['cum_n_candidates'], recall_steps)

        # Initialize array with default value 1;.0
        wasted_efforts = np.ones_like(actual_costs, dtype=float)

        # Perform division only where ideal_costs > 0
        np.divide(actual_costs, ideal_costs, out=wasted_efforts, where=(ideal_costs > 0))

        wasted_efforts -= 1.0  # Wasted effort is defined as (actual_cost / ideal_cost) - 1
        wasted_efforts[recall_steps > actual_max_recall] = np.nan

        return pd.DataFrame({'recall_target': recall_steps, 'wasted_effort': wasted_efforts})

    # Apply the function per group and combine results
    result = df.groupby(['query_idx', 'hue']).apply(_compute_group).reset_index(level=[0, 1]).reset_index(drop=True)

    return result.groupby(['hue', 'recall_target'], as_index=False)['wasted_effort'].mean()


def get_normalized_discounted_cumulative_gain(df: pd.DataFrame) -> pd.DataFrame:
    """Given a DataFrame with per-query recall values, compute the normalized discounted cumulative gain (NDCG).

    Args:
        df (pd.DataFrame): DataFrame containing per-query recall values.

    Returns:
        pd.DataFrame: DataFrame containing query IDs and their corresponding NDCG values.

    """
    df = df.copy()

    df['position'] = df.groupby(['query_idx', 'hue']).cumcount() + 1

    # Compute DCG using transform for proper index alignment
    df['dcg'] = df.groupby(['query_idx', 'hue'])['recall'].transform(
        lambda x: pd.Series((x.values / np.log2(np.arange(1, len(x) + 1) + 1)).cumsum(), index=x.index)  # noqa: PD011
    )

    # Compute Ideal DCG based on sorted recall values
    df['idcg'] = df.groupby(['query_idx', 'hue'])['recall'].transform(
        lambda x: pd.Series((np.sort(x.values)[::-1] / np.log2(np.arange(1, len(x) + 1) + 1)).cumsum(), index=x.index)
    )

    df['ndcg'] = np.where(df['idcg'] == 0, 0, df['dcg'] / df['idcg'])

    return df.groupby(['hue', 'position'], as_index=False)['ndcg'].mean()


def get_budget_allocation_across_levels(
    df: pd.DataFrame, *, ignore_zero_buckets_for_hues: list[str] | None = None, max_n_candidates: int = 50_000
) -> pd.DataFrame:
    df = df.copy()

    if ignore_zero_buckets_for_hues is not None:
        df = df[~((df['hue'].isin(ignore_zero_buckets_for_hues)) & (df['n_candidates'] == 0))]

    plot_df = df.groupby(['query_idx', 'hue', 'level_idx'], as_index=False)['n_candidates'].sum()
    plot_df['n_candidates'] = plot_df['n_candidates'].clip(upper=max_n_candidates)

    return plot_df


def get_per_query_recall(df: pd.DataFrame) -> pd.DataFrame:
    """Given a DataFrame with per-query recall values, compute the per-query recall.

    Args:
        df (pd.DataFrame): DataFrame containing per-query recall values.

    Returns:
        pd.DataFrame: DataFrame containing query IDs and their corresponding per-query recall values.

    """
    df = df.copy()
    return df.groupby(['query_idx', 'hue'], as_index=False)['recall'].sum()
