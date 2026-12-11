"""Generate per-experiment and master evaluation plots from DLI experiment results.

Usage
-----
    python individual_evaluation.py --root-path /path/to/experiments [--out-dir /path/to/out]

Outputs
-------
- ROOT_PATH/<version_id>/individual_results_<version_id>.html  (one per experiment)
- ROOT_PATH/master_results.html                                 (all experiments combined)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from experiments.experiment_evaluation.experiment_loader import (
    SEC_TO_MSEC,
    load_experiment_dir,
    load_experiments,
)

if TYPE_CHECKING:
    from collections.abc import Callable

# ── Visual constants ──────────────────────────────────────────────────────────

SEARCH_STRATEGY_COLORS: dict[str, str] = {
    'KNN_SS': '#1f77b4',
    'MD_SS': '#ff7f0e',
    'MDN_SS': '#2ca02c',
}

# Qualitative palette for experiments (cycles if more than 10)
_EXP_PALETTE = [
    '#636EFA',
    '#EF553B',
    '#00CC96',
    '#AB63FA',
    '#FFA15A',
    '#19D3F3',
    '#FF6692',
    '#B6E880',
    '#FF97FF',
    '#FECB52',
]

N_BINS = 50  # bins for per-query recall curves
MARKER_OPACITY = 0.5


def _exp_color(version_id: str, ordered_ids: list[str]) -> str:
    idx = ordered_ids.index(version_id) if version_id in ordered_ids else 0
    return _EXP_PALETTE[idx % len(_EXP_PALETTE)]


# ── Low-level plot primitives ─────────────────────────────────────────────────


def _add_lineplot(  # noqa: PLR0913
    fig: go.Figure,
    df: pd.DataFrame,
    x: str,
    y: str,
    row: int,
    col: int,
    color_map: dict[str, str],
    group_col: str,
    *,
    show_legend: bool = False,
    legendgrouptitle: str | None = None,
    customdata_col: str | None = None,
    hovertemplate: str | None = None,
) -> None:
    for cat in df[group_col].dropna().unique():
        sub = df[df[group_col] == cat].sort_values(x)
        color = color_map.get(str(cat), '#888')
        cd = sub[[customdata_col]].to_numpy() if customdata_col else None
        fig.add_trace(
            go.Scatter(
                x=sub[x],
                y=sub[y],
                mode='lines+markers',
                name=str(cat),
                line=dict(width=1, color=color),
                marker=dict(size=4),
                showlegend=show_legend,
                legendgroup=str(cat),
                legendgrouptitle_text=legendgrouptitle if show_legend else None,
                customdata=cd,
                hovertemplate=hovertemplate,
            ),
            row=row,
            col=col,
        )
    # grid
    fig.update_xaxes(
        tickmode='array',
        tickvals=df[x].dropna().unique(),
        showgrid=True,
        gridwidth=0.5,
        gridcolor='white',
        row=row,
        col=col,
    )
    fig.update_yaxes(showgrid=True, gridwidth=0.5, gridcolor='white', row=row, col=col)


def _add_vlines(
    fig: go.Figure,
    df: pd.DataFrame,
    row: int,
    col: int,
    color: str,
    legendgroup: str,
    *,
    show_legend: bool,
) -> None:
    """Add level-allocation markers as Scatter traces so they are legend-toggleable.

    The lines use a large data-coordinate span that is clipped naturally by the
    subplot's y-axis.  Annotations for the +N label are added separately via
    fig.add_annotation using yref='y domain' so they always appear at the top
    of the subplot regardless of the data range.
    """
    if 'n_added_levels' not in df.columns:
        return
    vals = df.loc[df['n_added_levels'] > 0, ['batch', 'n_added_levels']].dropna().drop_duplicates()
    first = True
    for _, r in vals.iterrows():
        # Scatter trace for the line — spans a huge y range, clipped by the axis
        fig.add_trace(
            go.Scatter(
                x=[r['batch'], r['batch']],
                y=[0, 1e12],
                mode='lines',
                line=dict(color=color, width=1.25, dash='dot'),
                name='Level allocations',
                legendgroup=legendgroup,
                legendgrouptitle_text=None,
                showlegend=show_legend and first,
                hoverinfo='skip',
            ),
            row=row,
            col=col,
        )
        # Annotation for the +N label — y=0.98 in domain coords = near top of subplot
        fig.add_annotation(
            x=r['batch'],
            y=0.98,
            yref='y domain',
            text=f'+{int(r["n_added_levels"])}',
            showarrow=False,
            font=dict(size=9, color=color),
            row=row,
            col=col,
        )
        first = False


# ── Per-query curve computation ───────────────────────────────────────────────


def _compute_recall_curves(
    per_query_df: pd.DataFrame,
    overhead_by_batch: dict[int, float],
) -> dict[int, pd.DataFrame]:
    """Return {batch: aggregated_df} with avg recall vs candidates and time."""
    result = {}
    for batch in sorted(per_query_df['batch'].unique()):
        bdf = per_query_df[per_query_df['batch'] == batch].copy()
        bdf = bdf.sort_values(['search_strategy', 'query_idx', 'rank'])

        g = bdf.groupby(['search_strategy', 'query_idx'])
        bdf['cumulated_recall'] = g['recall'].cumsum()
        bdf['total_time_ms'] = bdf['search_time_in_ms'] + overhead_by_batch.get(batch, 0.0)

        try:
            _, bin_edges = pd.cut(bdf['cumulated_n_candidates'], bins=N_BINS, retbins=True)
        except ValueError:
            continue
        bin_mids = (bin_edges[:-1] + bin_edges[1:]) / 2
        bdf['candidates_bin'] = pd.cut(bdf['cumulated_n_candidates'], bins=bin_edges, labels=False, include_lowest=True)

        qbin = (
            bdf.groupby(['search_strategy', 'query_idx', 'candidates_bin'], observed=True)
            .agg(cumulated_recall=('cumulated_recall', 'last'), total_time_ms=('total_time_ms', 'last'))
            .reset_index()
        )

        full_grid = (
            bdf[['search_strategy', 'query_idx']]
            .drop_duplicates()
            .merge(pd.DataFrame({'candidates_bin': range(N_BINS)}), how='cross')
        )
        merged = full_grid.merge(qbin, on=['search_strategy', 'query_idx', 'candidates_bin'], how='left').sort_values(
            ['search_strategy', 'query_idx', 'candidates_bin']
        )
        grp = merged.groupby(['search_strategy', 'query_idx'])
        merged['cumulated_recall'] = grp['cumulated_recall'].ffill().fillna(0)
        merged['total_time_ms'] = grp['total_time_ms'].ffill().fillna(0)
        merged['avg_n_candidates'] = merged['candidates_bin'].map(dict(enumerate(bin_mids)))

        result[batch] = (
            merged.groupby(['search_strategy', 'candidates_bin'], observed=True)
            .agg(
                avg_recall=('cumulated_recall', 'mean'),
                avg_n_candidates=('avg_n_candidates', 'first'),
                avg_time_ms=('total_time_ms', 'mean'),
            )
            .reset_index()
            .drop(columns='candidates_bin')
            .sort_values(['search_strategy', 'avg_n_candidates'])
        )
    return result


# ── Figure assembly helpers ───────────────────────────────────────────────────


def build_scenario_color_map(df: pd.DataFrame) -> dict[str, str]:
    """Build {scenario_id: color} from data, cycling through the palette."""
    if 'scenario_id' not in df.columns:
        return {}
    scenarios = sorted(df['scenario_id'].dropna().unique())
    return {s: _EXP_PALETTE[i % len(_EXP_PALETTE)] for i, s in enumerate(scenarios)}


def _plot_insert_lines(
    fig: go.Figure,
    insert_df: pd.DataFrame,
    color_map: dict[str, str],
    group_col: str,
    legendgroup_for_vlines: str,
    row: int,
    *,
    show_legend: bool = False,
) -> None:
    """Row: col1 = total_model_training_time, col2 = IPS."""
    for i, (metric, lbl) in enumerate(
        [('total_model_training_time', 'Model Training Time (s)'), ('IPS', 'Inserts Per Second')]
    ):
        if metric not in insert_df.columns:
            continue
        _add_lineplot(
            fig,
            insert_df,
            x='batch',
            y=metric,
            row=row,
            col=i + 1,
            color_map=color_map,
            group_col=group_col,
            show_legend=False,
            customdata_col='version_id',
            hovertemplate='<b>%{fullData.name}</b><br>batch=%{x}<br>'
            + lbl
            + '=%{y:.3f}<br>%{customdata[0]}<extra></extra>',
        )
        _add_vlines(
            fig,
            insert_df,
            row=row,
            col=i + 1,
            color=color_map.get(legendgroup_for_vlines, '#888'),
            legendgroup=legendgroup_for_vlines,
            show_legend=(i == 0 and show_legend),
        )
        y_vals = insert_df[metric].dropna()
        if not y_vals.empty:
            fig.update_yaxes(range=[0, y_vals.max() * 1.15], row=row, col=i + 1)
        fig.update_yaxes(title_text=lbl, row=row, col=i + 1)


def _plot_delete_lines(
    fig: go.Figure,
    delete_df: pd.DataFrame,
    color_map: dict[str, str],
    group_col: str,
    legendgroup_for_vlines: str,
    row: int,
    *,
    show_legend: bool = False,  # noqa: ARG001
) -> None:
    """Row: col1 = total rebuild time, col2 = DPS."""
    ddf = delete_df.copy()
    if 'mean_rebuild_time' in ddf.columns and 'n_object_operations' in ddf.columns:
        ddf['total_time_only_rebuild'] = ddf['mean_rebuild_time'] * ddf['n_object_operations']
    for i, (metric, lbl) in enumerate(
        [('total_time_only_rebuild', 'Total Rebuild Time (s)'), ('DPS', 'Deletes Per Second')]
    ):
        if metric not in ddf.columns:
            continue
        _add_lineplot(
            fig,
            ddf,
            x='batch',
            y=metric,
            row=row,
            col=i + 1,
            color_map=color_map,
            group_col=group_col,
            show_legend=False,
            customdata_col='version_id',
            hovertemplate='<b>%{fullData.name}</b><br>batch=%{x}<br>'
            + lbl
            + '=%{y:.3f}<br>%{customdata[0]}<extra></extra>',
        )
        _add_vlines(
            fig,
            ddf,
            row=row,
            col=i + 1,
            color=color_map.get(legendgroup_for_vlines, '#888'),
            legendgroup=legendgroup_for_vlines,
            show_legend=False,
        )
        y_vals = ddf[metric].dropna()
        if not y_vals.empty:
            fig.update_yaxes(range=[0, y_vals.max() * 1.15], row=row, col=i + 1)
        fig.update_yaxes(title_text=lbl, row=row, col=i + 1)


def _plot_search_over_batches(  # noqa: PLR0913
    fig: go.Figure,
    search_df: pd.DataFrame,
    insert_df: pd.DataFrame,
    color_map: dict[str, str],
    group_col: str,
    legendgroup_for_vlines: str,
    row: int,
    *,
    show_legend: bool = True,
) -> None:
    level_cols = ['batch', 'n_added_levels'] if 'n_added_levels' in insert_df.columns else ['batch']
    merged = search_df.merge(
        insert_df[level_cols].drop_duplicates('batch'), on='batch', how='left', suffixes=('', '_insert')
    )
    show = show_legend
    qps_col = 'QPS' if 'QPS' in merged.columns else 'queries_per_second'
    for i, (metric, lbl) in enumerate([('avg_recall', 'Recall'), (qps_col, 'QPS')]):
        if metric not in merged.columns:
            continue
        _add_lineplot(
            fig,
            merged,
            x='batch',
            y=metric,
            row=row,
            col=i + 1,
            color_map=color_map,
            group_col=group_col,
            show_legend=show,
            customdata_col='version_id',
            hovertemplate='<b>%{fullData.name}</b><br>batch=%{x}<br>'
            + lbl
            + '=%{y:.3f}<br>%{customdata[0]}<extra></extra>',
        )
        show = False
        _add_vlines(
            fig,
            merged,
            row=row,
            col=i + 1,
            color=color_map.get(legendgroup_for_vlines, '#888'),
            legendgroup=legendgroup_for_vlines,
            show_legend=False,
        )
        y_vals = merged[metric].dropna()
        if not y_vals.empty:
            y_min, y_max = y_vals.min(), y_vals.max()
            margin = (y_max - y_min) * 0.1 or y_max * 0.1
            fig.update_yaxes(range=[max(0, y_min - margin), y_max + margin], row=row, col=i + 1)
        fig.update_yaxes(title_text=lbl, row=row, col=i + 1)


def _plot_per_query_curves(
    fig: go.Figure,
    batch_aggs: dict[int, pd.DataFrame],
    color_map: dict[str, str],
    group_col: str,
    all_batches: list[int],
    row: int,
) -> None:
    """Per-query recall curves with a batch dropdown."""
    if not batch_aggs or not all_batches:
        return

    last_batch = all_batches[-1]
    n_before = len(fig.data)
    n_cats = len(color_map)

    for batch in all_batches:
        visible = batch == last_batch
        agg = batch_aggs.get(batch)
        if agg is None or agg.empty:
            for _ in range(2 * n_cats):
                fig.add_trace(go.Scatter(x=[], y=[], visible=visible, showlegend=False), row=row, col=1)
                fig.add_trace(go.Scatter(x=[], y=[], visible=visible, showlegend=False), row=row, col=2)
            continue
        for cat, color in color_map.items():
            sg = agg[agg[group_col] == cat] if group_col in agg.columns else agg
            kw = dict(
                mode='lines', line=dict(width=1, color=color), visible=visible, showlegend=False, legendgroup=str(cat)
            )
            fig.add_trace(go.Scatter(x=sg['avg_n_candidates'], y=sg['avg_recall'], name=str(cat), **kw), row=row, col=1)
            fig.add_trace(go.Scatter(x=sg['avg_time_ms'], y=sg['avg_recall'], name=str(cat), **kw), row=row, col=2)

    n_pq = len(fig.data) - n_before
    tpb = n_pq // len(all_batches)

    buttons = [
        dict(
            label=f'Batch {b}',
            method='update',
            args=[{'visible': [True] * n_before + [i // tpb == b_idx for i in range(n_pq)]}],
        )
        for b_idx, b in enumerate(all_batches)
    ]
    existing = list(fig.layout.updatemenus or [])
    fig.update_layout(
        updatemenus=[
            *existing,
            dict(
                buttons=buttons,
                direction='down',
                showactive=True,
                type='dropdown',
                x=0.5,
                y=0.22,
                xanchor='center',
                yanchor='top',
            ),
        ]
    )
    fig.update_xaxes(title_text='avg candidates visited', row=row, col=1)
    fig.update_xaxes(title_text='total search time (ms)', row=row, col=2)
    fig.update_yaxes(title_text='recall', row=row, col=1)


def _plot_cost_bar(
    fig: go.Figure,
    search_df: pd.DataFrame,
    insert_df: pd.DataFrame,
    delete_df: pd.DataFrame,
    row: int,
) -> None:
    """Stacked bar: search + insert + delete total time per batch."""
    n_queries = search_df['n_queries'].mean() if 'n_queries' in search_df.columns else 10_000
    s_mdn = search_df[search_df['search_strategy'] == 'MDN_SS'][['batch', 'avg_total_search_time']].copy()
    s_mdn['total_time'] = s_mdn['avg_total_search_time'] * n_queries

    fig.add_trace(
        go.Bar(
            x=s_mdn['batch'], y=s_mdn['total_time'], name='Search (MDN_SS)', marker_color='#9467bd', showlegend=True
        ),
        row=row,
        col=1,
    )
    for label, src, color in [
        ('Insert', insert_df, '#ff7f0e'),
        ('Delete', delete_df, '#d62728'),
    ]:
        if src.empty or 'total_time' not in src.columns:
            continue
        has_training = 'total_model_training_time' in src.columns
        tb = src[['batch', 'total_time'] + (['total_model_training_time'] if has_training else [])].copy()
        fig.add_trace(
            go.Bar(
                x=tb['batch'],
                y=tb['total_time'],
                name=label,
                marker_color=color,
                showlegend=True,
                customdata=tb[['total_model_training_time']].to_numpy() if has_training else None,
                hovertemplate=(
                    'batch: %{x}<br>total_time: %{y:.2f}s<br>model_training: %{customdata[0]:.2f}s<extra></extra>'
                    if has_training
                    else 'batch: %{x}<br>total_time: %{y:.2f}s<extra></extra>'
                ),
            ),
            row=row,
            col=1,
        )

    batches = sorted(insert_df['batch'].unique())
    fig.update_xaxes(title_text='batch', tickmode='array', tickvals=batches, row=row, col=1)
    fig.update_yaxes(title_text='total_time (s)', row=row, col=1)


# ── Legend helpers ────────────────────────────────────────────────────────────


def _add_color_reference_legend(fig: go.Figure, color_map: dict[str, str]) -> None:
    """Add one phantom trace per scenario to legend2 (non-interactive colour reference)."""
    for scenario, color in color_map.items():
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode='lines',
                name=scenario,
                line=dict(color=color, width=4),
                showlegend=True,
                legend='legend2',
            )
        )


def _add_experiment_toggle_legend(
    fig: go.Figure,
    ordered_ids: list[str],
    id_to_label: dict[str, str],
    vid_color_fn: Callable[[str], str],
) -> None:
    """Add one phantom trace per experiment to the default legend (toggleable).

    Clicking an entry toggles all traces sharing that experiment's legendgroup.
    The legend entry name is the version_id; the scenario label is shown on hover.
    """
    for vid in ordered_ids:
        label = id_to_label.get(vid, vid)
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode='lines',
                name=vid,
                line=dict(color=vid_color_fn(vid), width=2),
                hovertemplate=f'<b>{vid}</b><br>{label}<extra></extra>',
                showlegend=True,
                legendgroup=vid,  # same group as data traces → click toggles all
                legend='legend',
            )
        )


def _add_vline_toggle(fig: go.Figure) -> None:
    """Add Show / Hide level markers buttons that toggle all vline traces."""
    is_vline = [getattr(t, 'name', '') == 'Level allocations' for t in fig.data]
    n = len(fig.data)
    existing = list(fig.layout.updatemenus or [])
    fig.update_layout(
        updatemenus=[
            *existing,
            dict(
                type='buttons',
                direction='right',
                buttons=[
                    dict(label='Show level markers', method='restyle', args=[{'visible': [True] * n}]),
                    dict(label='Hide level markers', method='restyle', args=[{'visible': [not v for v in is_vline]}]),
                ],
                x=1.0,
                y=1.02,
                xanchor='right',
                yanchor='bottom',
                showactive=True,
            ),
        ]
    )
    # Disable legend item clicks — legend is informational only
    fig.update_layout(legend=dict(itemclick=False, itemdoubleclick=False))


# ── Individual experiment figure ──────────────────────────────────────────────


def make_individual_figure(
    version_id: str,
    search_df: pd.DataFrame,
    insert_df: pd.DataFrame,
    delete_df: pd.DataFrame,
    per_query_df: pd.DataFrame,
    all_batches: list[int],
    scenario_color_map: dict[str, str] | None = None,
) -> go.Figure:
    """5-row figure for a single experiment (all search strategies).

    Row 1: insert (model training time, IPS)
    Row 2: delete (rebuild time, DPS)
    Row 3: search quality over batches (recall, QPS) — coloured by search strategy
    Row 4: per-query recall curves with batch dropdown
    Row 5: total cost stacked bar
    """
    sid = search_df['scenario_id'].iloc[0] if 'scenario_id' in search_df.columns and not search_df.empty else ''
    color_map = scenario_color_map or build_scenario_color_map(search_df)
    exp_color = color_map.get(sid, _EXP_PALETTE[0])

    overhead_by_batch = _get_overhead(search_df)
    pq_df_here = (
        per_query_df[per_query_df['search_strategy'].isin(SEARCH_STRATEGY_COLORS)]
        if not per_query_df.empty
        else pd.DataFrame()
    )
    batch_aggs = _compute_recall_curves(pq_df_here, overhead_by_batch) if not pq_df_here.empty else {}

    fig = _make_grid(rows=5, title=f'Experiment: {version_id}', cost_bar=True)

    # Rows 1-2: single experiment colour, no legend
    _plot_insert_lines(
        fig,
        insert_df,
        {version_id: exp_color},
        group_col='version_id',
        legendgroup_for_vlines=version_id,
        row=1,
        show_legend=False,
    )
    _plot_delete_lines(
        fig,
        delete_df,
        {version_id: exp_color},
        group_col='version_id',
        legendgroup_for_vlines=version_id,
        row=2,
        show_legend=False,
    )

    # Row 3: search strategies shown with their own legend (interactive is fine here)
    _plot_search_over_batches(
        fig,
        search_df,
        insert_df,
        SEARCH_STRATEGY_COLORS,
        group_col='search_strategy',
        legendgroup_for_vlines=version_id,
        row=3,
        show_legend=True,
    )
    _plot_per_query_curves(
        fig, batch_aggs, SEARCH_STRATEGY_COLORS, group_col='search_strategy', all_batches=all_batches, row=4
    )
    _plot_cost_bar(fig, search_df, insert_df, delete_df, row=5)

    fig.update_xaxes(title_text='batch', row=3, col=1)
    fig.update_xaxes(title_text='batch', row=3, col=2)
    _add_vline_toggle(fig)
    fig.update_layout(height=1600, width=1200, barmode='stack')
    return fig


# ── Master figure ─────────────────────────────────────────────────────────────


def make_master_figure(  # noqa: C901, PLR0913, PLR0912, PLR0915
    search_df: pd.DataFrame,
    insert_df: pd.DataFrame,
    delete_df: pd.DataFrame,
    per_query_df: pd.DataFrame,
    all_batches: list[int],
    ordered_ids: list[str],
    id_to_label: dict[str, str],
    scenario_color_map: dict[str, str] | None = None,
) -> go.Figure:
    """4-row master figure — one line per experiment, MDN_SS only, coloured by scenario_id.

    Lines are coloured by scenario_id. Legend shows scenario → colour mapping (non-interactive).
    Version_id is shown on hover. Level markers can be toggled via a button.

    Row 1: insert (model training time, IPS)
    Row 2: delete (rebuild time, DPS)
    Row 3: search quality over batches (recall, QPS)
    Row 4: per-query recall curves with batch dropdown
    """
    # search_df and per_query_df are already filtered to the correct strategy per
    # experiment by main() — do NOT re-filter here.
    mdn_search = search_df
    mdn_pq = per_query_df if not per_query_df.empty else pd.DataFrame()

    color_map = scenario_color_map or build_scenario_color_map(search_df)

    def _vid_color(vid: str) -> str:
        if 'scenario_id' not in mdn_search.columns:
            return _EXP_PALETTE[ordered_ids.index(vid) % len(_EXP_PALETTE)]
        sub = mdn_search[mdn_search['version_id'] == vid]
        sid = sub['scenario_id'].iloc[0] if not sub.empty else ''
        return color_map.get(sid, _EXP_PALETTE[ordered_ids.index(vid) % len(_EXP_PALETTE)])

    # Per-query curves per experiment x batch
    batch_aggs_master: dict[int, pd.DataFrame] = {}
    for batch in all_batches:
        frames = []
        for vid in ordered_ids:
            sub_pq = mdn_pq[mdn_pq['version_id'] == vid] if not mdn_pq.empty else pd.DataFrame()
            sub_s = mdn_search[mdn_search['version_id'] == vid]
            overhead = _get_overhead(sub_s)
            agg = _compute_recall_curves(sub_pq[sub_pq['batch'] == batch], overhead) if not sub_pq.empty else {}
            if batch in agg and not agg[batch].empty:
                df = agg[batch].copy()
                df['version_id'] = vid
                frames.append(df)
        if frames:
            batch_aggs_master[batch] = pd.concat(frames, ignore_index=True)

    fig = _make_grid(rows=4, title='Master — all experiments (MDN_SS)', cost_bar=False)

    for vid in ordered_ids:
        color = _vid_color(vid)
        label = id_to_label.get(vid, vid)
        vi = mdn_search[mdn_search['version_id'] == vid]
        ii = insert_df[insert_df['version_id'] == vid]
        di = delete_df[delete_df['version_id'] == vid]

        # One legend entry per experiment: the first trace of this vid has showlegend=True.
        # All remaining traces (same legendgroup) are hidden from legend but toggled together.
        # Clicking the legend entry shows/hides ALL traces for this experiment incl. vlines.
        hover = f'<b>{label}</b><br>%{{customdata[0]}}<br>batch=%{{x}}<br>%{{y:.3f}}<extra></extra>'
        legend_shown = False  # tracks whether we have emitted the one legend entry for this vid

        def _line(
            df: pd.DataFrame,
            metric: str,
            *,
            row: int,
            col: int,
            _label: str = label,
            _color: str = color,
            _vid: str = vid,
            _hover: str = hover,
        ) -> None:
            nonlocal legend_shown
            if metric not in df.columns or df.empty:
                return
            show = not legend_shown
            fig.add_trace(
                go.Scatter(
                    x=df['batch'],
                    y=df[metric],
                    mode='lines+markers',
                    name=_label,
                    line=dict(width=1, color=_color),
                    marker=dict(size=4),
                    legendgroup=_vid,
                    showlegend=show,
                    customdata=df[['version_id']].to_numpy(),
                    hovertemplate=_hover,
                ),
                row=row,
                col=col,
            )
            legend_shown = True

        # Row 1 — insert
        for i, metric in enumerate(['total_model_training_time', 'IPS']):
            _line(ii, metric, row=1, col=i + 1)
            _add_vlines(fig, ii, row=1, col=i + 1, color=color, legendgroup=vid, show_legend=False)

        # Row 2 — delete
        ddf = di.copy()
        if 'mean_rebuild_time' in ddf.columns and 'n_object_operations' in ddf.columns:
            ddf['total_time_only_rebuild'] = ddf['mean_rebuild_time'] * ddf['n_object_operations']
        for i, metric in enumerate(['total_time_only_rebuild', 'DPS']):
            _line(ddf, metric, row=2, col=i + 1)
            _add_vlines(fig, ddf, row=2, col=i + 1, color=color, legendgroup=vid, show_legend=False)

        # Row 3 — search over batches
        qps_col = 'QPS' if 'QPS' in vi.columns else 'queries_per_second'
        level_cols_i = ['batch', 'n_added_levels'] if 'n_added_levels' in ii.columns else ['batch']
        merged = vi.merge(ii[level_cols_i].drop_duplicates('batch'), on='batch', how='left', suffixes=('', '_i'))
        for i, metric in enumerate(['avg_recall', qps_col]):
            _line(merged, metric, row=3, col=i + 1)
            _add_vlines(fig, merged, row=3, col=i + 1, color=color, legendgroup=vid, show_legend=False)

    # Reset row 1 & 2 y-axes after all experiments to prevent 1e12 from vlines
    for i, metric in enumerate(['total_model_training_time', 'IPS']):
        all_vals = insert_df[metric].dropna() if metric in insert_df.columns else pd.Series(dtype=float)
        if not all_vals.empty:
            fig.update_yaxes(range=[0, all_vals.max() * 1.15], row=1, col=i + 1)

    delete_df_with_rebuild = delete_df.copy()
    if (
        'mean_rebuild_time' in delete_df_with_rebuild.columns
        and 'n_object_operations' in delete_df_with_rebuild.columns
    ):
        delete_df_with_rebuild['total_time_only_rebuild'] = (
            delete_df_with_rebuild['mean_rebuild_time'] * delete_df_with_rebuild['n_object_operations']
        )

    for i, metric in enumerate(['total_time_only_rebuild', 'DPS']):
        all_vals = (
            delete_df_with_rebuild[metric].dropna()
            if metric in delete_df_with_rebuild.columns
            else pd.Series(dtype=float)
        )
        if not all_vals.empty:
            fig.update_yaxes(range=[0, all_vals.max() * 1.15], row=2, col=i + 1)

    # Reset row-3 y-axes after all vlines
    qps_col = 'QPS' if 'QPS' in mdn_search.columns else 'queries_per_second'
    for i, metric in enumerate(['avg_recall', qps_col]):
        all_vals = mdn_search[metric].dropna() if metric in mdn_search.columns else pd.Series(dtype=float)
        if not all_vals.empty:
            y_min, y_max = all_vals.min(), all_vals.max()
            margin = (y_max - y_min) * 0.1 or y_max * 0.1
            fig.update_yaxes(range=[max(0, y_min - margin), y_max + margin], row=3, col=i + 1)

    # Row 4 — per-query curves (same colour map, grouped by version_id)
    vid_color_map = {vid: _vid_color(vid) for vid in ordered_ids}
    _plot_per_query_curves(
        fig, batch_aggs_master, vid_color_map, group_col='version_id', all_batches=all_batches, row=4
    )

    # ── Legends and toggle button ─────────────────────────────────────────────
    # 1. Toggleable per-experiment legend (default legend, left column)
    _add_experiment_toggle_legend(fig, ordered_ids, id_to_label, _vid_color)
    # 2. Non-interactive scenario colour reference (legend2, below experiments)
    _add_color_reference_legend(fig, color_map)
    # 3. Global vline toggle button
    _add_vline_toggle(fig)

    fig.update_layout(
        height=1400,
        width=1500,
        legend=dict(
            title=dict(text='Experiments'),
            itemclick='toggle',
            itemdoubleclick='toggleothers',
            x=1.02,
            y=1.0,
            xanchor='left',
            yanchor='top',
        ),
        legend2=dict(
            title=dict(text='Scenario colours'),
            itemclick=False,
            itemdoubleclick=False,
            x=1.02,
            y=0.45,
            xanchor='left',
            yanchor='top',
        ),
    )

    fig.update_yaxes(title_text='Model Training Time (s)', row=1, col=1)
    fig.update_yaxes(title_text='IPS', row=1, col=2)
    fig.update_yaxes(title_text='Total Rebuild Time (s)', row=2, col=1)
    fig.update_yaxes(title_text='DPS', row=2, col=2)
    fig.update_xaxes(title_text='batch', row=3, col=1)
    fig.update_xaxes(title_text='batch', row=3, col=2)
    return fig


# ── Shared helpers ────────────────────────────────────────────────────────────


def _make_grid(rows: int, title: str, *, cost_bar: bool = False) -> go.Figure:
    base_titles = [
        'Model Training Time per Batch',
        'IPS per Batch',
        'Total Rebuild Time per Batch',
        'DPS per Batch',
        'Recall over Batches',
        'QPS over Batches',
        'Recall vs Candidates Visited',
        'Recall vs Total Search Time (ms)',
    ]
    cost_titles = ['Total Cost per Batch', '']
    titles = base_titles[: rows * 2 - (2 if cost_bar else 0)]
    if cost_bar:
        titles += cost_titles
    specs = [[{}, {}]] * (rows - (1 if cost_bar else 0))
    if cost_bar:
        specs += [[{'colspan': 2}, None]]
    return go.Figure(
        make_subplots(
            rows=rows,
            cols=2,
            subplot_titles=titles,
            specs=specs,
            vertical_spacing=0.07,
        )
    ).update_layout(title=title)


def _get_overhead(search_df: pd.DataFrame) -> dict[int, float]:
    if search_df.empty:
        return {}
    return (
        search_df[['batch', 'avg_model_evaluation_time', 'avg_bucket_selection_time']]
        .groupby('batch')
        .mean()
        .apply(lambda r: (r['avg_model_evaluation_time'] + r['avg_bucket_selection_time']) * SEC_TO_MSEC, axis=1)
        .to_dict()
    )


# ── Public API ────────────────────────────────────────────────────────────────


def generate_individual(
    exp_dir: Path,
    out_dir: Path | None = None,
    scenario_color_map: dict[str, str] | None = None,
) -> Path:
    """Load a single experiment directory and write its individual HTML plot.

    Args:
        exp_dir: Path to the experiment result directory (must contain experiment.log).
        out_dir: Where to write the HTML.  Defaults to ``exp_dir`` itself.
        scenario_color_map: Optional pre-built colour map; built from data if omitted.

    Returns:
        Path to the written HTML file.

    """
    out_dir = out_dir or exp_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    data = load_experiment_dir(exp_dir)
    if data is None:
        raise ValueError(f'No valid experiment found at {exp_dir} (missing experiment.log?)')

    vid = exp_dir.name
    s = data['search']
    i = data['insert']
    d = data['delete']
    p = data['per_query']

    if s.empty:
        raise ValueError(f'No search data found in {exp_dir}')

    all_batches = sorted(p['batch'].unique()) if not p.empty else []
    cmap = scenario_color_map or build_scenario_color_map(s)

    fig = make_individual_figure(vid, s, i, d, p, all_batches, cmap)
    out_html = out_dir / f'individual_results_{vid}.html'
    fig.write_html(str(out_html))
    try:
        fig.write_image(str(out_dir / f'individual_results_{vid}.png'))
    except Exception as e:  # noqa: BLE001
        print(f'  PNG export failed: {e}')
    print(f'Saved {out_html}')
    return out_html


def main(root_path: Path, out_dir: Path, no_master: bool, no_individual: bool) -> None:  # noqa: FBT001, PLR0915, C901
    """Generate individual plots for all experiments and a combined master plot."""
    data = load_experiments(root_path)
    search_df = data['search']
    insert_df = data['insert']
    delete_df = data['delete']
    per_query_df = data['per_query']

    if search_df.empty:
        print('No experiments found.')
        return

    ordered_ids = (
        list(search_df['version_id'].cat.categories)
        if hasattr(search_df['version_id'], 'cat')
        else sorted(search_df['version_id'].unique())
    )
    all_batches = sorted(per_query_df['batch'].unique()) if not per_query_df.empty else []

    id_to_label: dict[str, str] = {}
    for vid in ordered_ids:
        sub = search_df[search_df['version_id'] == vid]
        sid = sub['scenario_id'].iloc[0] if 'scenario_id' in sub.columns and not sub.empty else ''
        lbl = sub['label'].iloc[0] if 'label' in sub.columns and not sub.empty else ''
        id_to_label[vid] = f'{sid} — {lbl}' if sid and lbl else sid or lbl or vid

    scenario_color_map = build_scenario_color_map(search_df)

    # ── Individual plots ──────────────────────────────────────────────────────
    if not no_individual:
        for vid in ordered_ids:
            s = search_df[search_df['version_id'] == vid]
            i = insert_df[insert_df['version_id'] == vid]
            d = delete_df[delete_df['version_id'] == vid]
            p = per_query_df[per_query_df['version_id'] == vid] if not per_query_df.empty else pd.DataFrame()

            if s.empty:
                continue

            fig = make_individual_figure(vid, s, i, d, p, all_batches, scenario_color_map)
            out_html = out_dir / f'individual_results_{vid}.html'
            fig.write_html(str(out_html))
            try:
                fig.write_image(str(out_dir / f'individual_results_{vid}.png'))
            except Exception as e:  # noqa: BLE001
                print(f'  PNG export failed for {vid}: {e}')
            print(f'Saved {out_html}')

    # ── Master plot ───────────────────────────────────────────────────────────
    if not no_master:
        _preferred = ('MDN_SS', 'default', 'DefaultSearchStrategy')
        master_parts, master_pq_parts, master_ids = [], [], []
        for vid in ordered_ids:
            exp_s = search_df[search_df['version_id'] == vid]
            exp_pq = per_query_df[per_query_df['version_id'] == vid] if not per_query_df.empty else pd.DataFrame()
            chosen = next((s for s in _preferred if s in exp_s['search_strategy'].to_numpy()), None)
            if chosen is None:
                print(f'Warning: {vid} has no MDN_SS or default strategy — skipped in master.')
                continue
            master_parts.append(exp_s[exp_s['search_strategy'] == chosen])
            if not exp_pq.empty:
                master_pq_parts.append(exp_pq[exp_pq['search_strategy'] == chosen])
            master_ids.append(vid)
            print(f'  {vid}: master using strategy {chosen}')

        if not master_parts:
            print('Warning: no experiments qualify for master plot.')
            return

        mdn_search = pd.concat(master_parts, ignore_index=True)
        mdn_pq = pd.concat(master_pq_parts, ignore_index=True) if master_pq_parts else pd.DataFrame()

        master_fig = make_master_figure(
            mdn_search,
            insert_df,
            delete_df,
            mdn_pq,
            all_batches,
            master_ids,
            id_to_label,
            scenario_color_map,
        )
        master_html = out_dir / 'master_results.html'
        master_fig.write_html(str(master_html))
        print(f'Saved {master_html}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate DLI evaluation plots.')
    parser.add_argument(
        '--root-path',
        type=Path,
        default=Path(__file__).parents[2] / 'experiments' / 'results',
        help='Root directory containing experiment subdirectories (default: experiments/results/).',
    )
    parser.add_argument('--out-dir', type=Path, default=None, help='Output directory (default: ROOT_PATH/plots).')
    parser.add_argument(
        '--no-master', action='store_true', help='Skip generating the master plot (only individual plots).'
    )
    parser.add_argument(
        '--no-individual', action='store_true', help='Skip generating individual plots (only master plot).'
    )
    args = parser.parse_args()

    root = args.root_path
    out = args.out_dir or root / 'plots'
    out.mkdir(parents=True, exist_ok=True)
    main(root, out, args.no_master, args.no_individual)
