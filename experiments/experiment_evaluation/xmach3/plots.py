from __future__ import annotations

import re
from typing import TYPE_CHECKING, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import rcParams
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from matplotlib.axes import Axes


"""Helper functions for plotting experiment results."""

plt.rcParams.update(
    {
        'font.size': 16,  # base text size
        'axes.titlesize': 16,  # subplot/axes title
        'axes.labelsize': 14,  # x and y axis labels
        'xtick.labelsize': 10,  # x tick labels
        'ytick.labelsize': 12,  # y tick labels
        'legend.fontsize': 14,  # legend items
        'figure.titlesize': 16,  # suptitle (larger than subplot titles)
    }
)


def create_heatmap(  # noqa: PLR0913
    df: pd.DataFrame,
    x: str,
    y: str,
    value: str,
    title: str,
    xlabel: str,
    ylabel: str,
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    pivot_table = df.pivot_table(index=y, columns=x, values=value, aggfunc='mean')
    ax = sns.heatmap(pivot_table, annot=True, fmt='.2f', cmap='YlGnBu', ax=ax)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    fig = ax.get_figure()
    assert isinstance(fig, Figure)

    return fig, ax


def create_scatterplot(  # noqa: PLR0913
    df: pd.DataFrame,
    x: str,
    y: str,
    title: str,
    xlabel: str,
    ylabel: str,
    hue: str | None = None,
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    ax = sns.scatterplot(data=df, x=x, y=y, hue=hue, ax=ax, alpha=0.1)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    fig = ax.get_figure()
    assert isinstance(fig, Figure)

    return fig, ax


def create_histogram(  # noqa: PLR0913
    df: pd.DataFrame,
    x: str,
    title: str,
    xlabel: str,
    ylabel: str,
    discrete: bool = False,  # noqa: FBT001, FBT002
    binwidth: float | None = None,
    binrange: tuple[float, float] | None = None,
    hue: str | None = None,
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    ax = sns.histplot(
        data=df,
        x=x,
        ax=ax,
        hue=hue,
        discrete=discrete,
        binwidth=binwidth,
        binrange=binrange,
    )
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    if discrete:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    fig = ax.get_figure()
    assert isinstance(fig, Figure)

    return fig, ax


def create_lineplot(  # noqa: PLR0913
    df: pd.DataFrame,
    x: str,
    y: str,
    title: str,
    xlabel: str,
    ylabel: str,
    hue: str | None,
    marker: str | None = 'o',
    ax: Axes | None = None,
    markevery: float | None = 1,
    linewidth: float = 2.0,
    markersize: float = 6.0,
    ylim: tuple[float, float] = (0, 105),
    oracle_color: str = 'tab:red',
) -> tuple[Figure, Axes]:
    dashes: dict[str, tuple[int | float, ...]] | bool = False
    palette: dict[str, tuple[float, float, float] | str] | None = None
    markers_map: dict[str, str] | bool = False
    hue_order: list[str] | None = None

    if hue is not None and hue in df.columns:
        raw_cats = list(dict.fromkeys(df[hue].dropna().tolist()))

        # Sort numerically by alpha value if present, keeping oracle at the end
        def _sort_key(cat: str) -> tuple[int, float, str]:
            s = str(cat)
            if 'oracle' in s.lower():
                return (1, float('inf'), s)
            match = re.search(r'alpha\s*=\s*([0-9]*\.?[0-9]+)', s, re.IGNORECASE)
            return (0, float(match.group(1)) if match else 0.0, s)

        hue_order = sorted(raw_cats, key=_sort_key)
        non_oracle = [c for c in hue_order if 'oracle' not in str(c).lower()]

        dash_cycle = [
            (4, 2),  # medium dash
            (1.5, 2),  # dotted-like short dash
            (6, 2, 1.5, 2),  # dash-dot
            (8, 2),  # long dash
            (3, 1.5, 1, 1.5),
        ]
        # seq_colors = [c for i, c in enumerate(sns.color_palette()) if i != 3]
        factor = 0.8
        raw_colors = sns.color_palette('mako', n_colors=max(len(non_oracle), 1))
        seq_colors = [tuple(max(0.0, min(1.0, c * factor)) for c in rgb[:3]) for rgb in raw_colors][::-1]
        marker_cycle = ['s', '^', 'D', 'v', 'P', 'X', '*']

        dashes = {}
        palette = {}
        markers_map = {}
        seq_idx = 0

        for cat in hue_order:
            if 'oracle' in str(cat).lower():
                dashes[cat] = ()  # Solid full line for oracle
                palette[cat] = oracle_color
                markers_map[cat] = marker or 'o'
            else:
                dashes[cat] = dash_cycle[seq_idx % len(dash_cycle)]
                palette[cat] = seq_colors[seq_idx]
                markers_map[cat] = marker_cycle[seq_idx % len(marker_cycle)]
                seq_idx += 1

    ax = sns.lineplot(
        x=x,
        y=y,
        hue=hue,
        hue_order=hue_order,
        palette=palette,
        style=hue if dashes else None,
        dashes=False,
        markers=markers_map if marker else False,
        markevery=markevery,
        markersize=markersize,
        markeredgewidth=0.6,
        linewidth=linewidth,
        data=df,
        ax=ax,
    )

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_ylim(*ylim)
    unique_x = sorted(df[x].unique())
    if len(unique_x) <= 15:  # noqa: PLR2004
        ax.set_xticks(unique_x)
    ax.grid(True, linestyle='--', alpha=0.35)
    ax.spines[['top', 'right']].set_visible(False)

    fig = ax.get_figure()
    assert isinstance(fig, Figure)

    return fig, ax


DEFAULT_PALETTE = sns.color_palette(n_colors=10)  # Default Seaborn color palette with 10 colors
COLOR_MAP: dict[str, tuple[float, float, float]] = {
    'mdn': DEFAULT_PALETTE[0],  # default Seaborn blue
    'level oracle': DEFAULT_PALETTE[3],  # default Seaborn red
}


def create_barplot(  # noqa: PLR0913
    df: pd.DataFrame,
    x: str,
    y: str,
    title: str,
    xlabel: str,
    ylabel: str,
    x_scale: str | None = None,
    y_scale: str | None = None,
    xerr: str | None = None,
    hue: str | None = None,
    ax: Axes | None = None,
    palette: dict[str, str] | str | None = None,
) -> tuple[Figure, Axes]:
    resolved_palette = palette
    if resolved_palette is None and hue is not None and hue in df:
        categories = pd.Index(df[hue].dropna().unique()).tolist()
        default_colors = sns.color_palette(n_colors=max(len(categories), 1))
        resolved_palette = {
            cat: COLOR_MAP.get(str(cat).lower(), default_colors[i % len(default_colors)])
            for i, cat in enumerate(categories)
        }

    ax = sns.barplot(
        data=df,
        x=x,
        y=y,
        ax=ax,
        hue=hue,
        palette=resolved_palette,
        errorbar=xerr,
    )

    if x_scale is not None:
        ax.set_xscale(x_scale)
    if y_scale is not None:
        ax.set_yscale(y_scale)

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    fig = ax.get_figure()
    assert isinstance(fig, Figure)

    return fig, ax


def _extract_legend_items(ax: Axes) -> tuple[list, list[str]]:
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        return handles, labels

    leg = ax.get_legend()
    if leg is not None:
        leg_handles = getattr(leg, 'legend_handles', None)
        if leg_handles is None:
            leg_handles = getattr(leg, 'legendHandles', [])
        leg_labels = [t.get_text() for t in leg.get_texts()]
        if leg_handles and leg_labels:
            return list(leg_handles), leg_labels

    return [], []


def _format_millions(decimals: int = 1) -> FuncFormatter:
    def _formatter(val: float, _pos: int) -> str:
        if val == 0:
            return '0'
        scaled = val / 1_000_000
        if decimals > 0:
            formatted = f'{scaled:.{decimals}f}'.rstrip('0').rstrip('.')
            return f'{formatted}M'
        return f'{scaled:.0f}M'

    return FuncFormatter(_formatter)


def create_stacked_barplot(  # noqa: C901, PLR0912, PLR0913, PLR0915
    df: pd.DataFrame,
    x: str,
    feature_cols: list[str],
    title: str | None,
    xlabel: str,
    ylabel: str,
    feature_col_labels: list[str] | None = None,
    hue: str | None = None,
    ax: Axes | None = None,
    palette_start: int = 0,
    set_fig_suptitle: bool | None = None,  # noqa: FBT001
    orientation: Literal['horizontal', 'vertical'] = 'horizontal',
    millions: bool = True,  # noqa: FBT001, FBT002
    millions_decimals: int = 1,
) -> tuple[Figure, Axes]:
    if orientation not in ('horizontal', 'vertical'):
        msg = f"Invalid orientation {orientation!r}; expected 'horizontal' or 'vertical'."
        raise ValueError(msg)

    is_horizontal = orientation == 'horizontal'
    default_colors = rcParams['axes.prop_cycle'].by_key()['color']
    colors = [default_colors[(palette_start + i) % len(default_colors)] for i in range(len(feature_cols))]
    labels = feature_col_labels if feature_col_labels is not None else feature_cols
    should_set_suptitle = (ax is None) if set_fig_suptitle is None else set_fig_suptitle

    if hue is None:
        stacked_df = df.groupby(x, observed=False)[feature_cols].sum()
        ax_plot = stacked_df.plot(
            kind='barh' if is_horizontal else 'bar',
            stacked=True,
            color=colors,
            ax=ax,
        )
        fig = ax_plot.get_figure()
        assert isinstance(fig, Figure)
        ax_plot.legend(
            labels,
            loc='lower center',
            bbox_to_anchor=(0.3, 1.02),
            ncol=2,
            frameon=False,
            columnspacing=1.5,
        )
    else:
        if ax is None:
            fig, ax_plot = plt.subplots()
        else:
            ax_plot = ax
            fig = ax_plot.get_figure()
            assert isinstance(fig, Figure)

        grouped = df.groupby([x, hue], observed=False)[feature_cols].sum().unstack(fill_value=0)  # noqa: PD010
        categories = grouped.index.tolist()
        hue_values = df[hue].dropna().unique().tolist()
        n_hues = max(len(hue_values), 1)
        pos_base = np.arange(len(categories), dtype=float)

        group_span = 0.8
        slot_width = group_span / n_hues
        offsets = np.linspace(
            -(group_span - slot_width) / 2,
            (group_span - slot_width) / 2,
            n_hues,
        )

        # Hatch patterns distinguish hue levels while keeping feature colors consistent
        hatches = ['', '//', '\\\\', 'xx', '..', '++']

        for h_idx, h_val in enumerate(hue_values):
            base_stack = np.zeros(len(categories), dtype=float)
            pos = pos_base + offsets[h_idx]
            hatch = hatches[h_idx % len(hatches)]

            for f_idx, f_col in enumerate(feature_cols):
                vals = grouped[(f_col, h_val)].reindex(categories, fill_value=0).to_numpy(dtype=float)
                if is_horizontal:
                    ax_plot.barh(
                        pos,
                        vals,
                        left=base_stack,
                        height=slot_width * 0.92,
                        color=colors[f_idx],
                        hatch=hatch,
                        edgecolor='white',
                        linewidth=0.5,
                    )
                else:
                    ax_plot.bar(
                        pos,
                        vals,
                        bottom=base_stack,
                        width=slot_width * 0.92,
                        color=colors[f_idx],
                        hatch=hatch,
                        edgecolor='white',
                        linewidth=0.5,
                    )
                base_stack += vals

        cat_labels = [str(c) for c in categories]
        if is_horizontal:
            ax_plot.set_yticks(pos_base)
            ax_plot.set_yticklabels(cat_labels)
        else:
            ax_plot.set_xticks(pos_base)
            ax_plot.set_xticklabels(cat_labels)

        feature_handles = [
            plt.Rectangle((0, 0), 1, 1, facecolor=colors[i], edgecolor='white') for i in range(len(feature_cols))
        ]
        hue_handles = [
            plt.Rectangle(
                (0, 0),
                1,
                1,
                facecolor='lightgray',
                hatch=hatches[i % len(hatches)],
                edgecolor='black',
            )
            for i in range(n_hues)
        ]
        ax_plot.legend(
            feature_handles + hue_handles,
            list(labels) + [f'{h}' for h in hue_values],
            loc='lower center',
            bbox_to_anchor=(0.3, 1.02),
            ncol=2,
            frameon=False,
            columnspacing=1.5,
        )

    ax_plot.set_xlabel(xlabel)
    ax_plot.set_ylabel(ylabel)
    if millions:
        formatter = _format_millions(decimals=millions_decimals)
        # Numeric values sit on the y-axis for vertical bars and x-axis for horizontal bars
        if is_horizontal:
            ax_plot.xaxis.set_major_formatter(formatter)
        else:
            ax_plot.yaxis.set_major_formatter(formatter)

    if should_set_suptitle and title is not None:
        fig.suptitle(title, x=0.5, y=0.94, ha='center', va='top')
    elif title is not None and ax is not None:
        ax_plot.set_title(title)
    return fig, ax_plot


def create_boxplot(  # noqa: PLR0913
    df: pd.DataFrame,
    x: str,
    y: str,
    hue: str | None,
    title: str,
    xlabel: str,
    ylabel: str,
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    ax = sns.boxplot(
        data=df,
        x=x,
        y=y,
        ax=ax,
        hue=hue,
    )

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    fig = ax.get_figure()
    assert isinstance(fig, Figure)

    return fig, ax


def create_diverging_bar_plot(  # noqa: PLR0913
    df: pd.DataFrame,
    x: str,
    y: str,
    title: str,
    xlabel: str,
    ylabel: str,
    hue: str | None = None,
    ax: Axes | None = None,
    legend_labels: dict[str, str] | None = None,
    legend_title: str | None = None,
) -> tuple[Figure, Axes]:
    if ax is None:
        _, ax = plt.subplots()

    sns.barplot(
        data=df,
        x=x,
        y=y,
        hue=hue,
        ax=ax,
    )

    ax.axvline(0, color='black', linewidth=1.0)
    ax.grid(axis='x', linestyle='--', alpha=0.4)
    ax.set_axisbelow(True)

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    if hue is not None and ax.get_legend() is not None:
        handles, labels = ax.get_legend_handles_labels()
        if legend_labels:
            labels = [legend_labels.get(lbl, lbl) for lbl in labels]
        ax.legend(
            handles=handles,
            labels=labels,
            title=legend_title,
            loc='upper center',
            bbox_to_anchor=(0.5, 1.15),
            ncol=len(labels),
            frameon=False,
        )

    fig = ax.get_figure()
    assert isinstance(fig, Figure)

    return fig, ax


def create_grid_of_plots(  # noqa: C901, PLR0913
    items: list,
    plot_func: Callable,
    titles: list[str],
    figsize: tuple[int, int],
    title: str | None = None,
    n_cols: int = 2,
    legend_labels: dict[str, str] | None = None,
    sharex: bool = True,  # noqa: FBT001, FBT002
    sharey: bool = True,  # noqa: FBT001, FBT002
    **kwargs,  # noqa: ANN003
) -> tuple[Figure, np.ndarray]:
    n_items = len(items)
    nrows = int(np.ceil(n_items / n_cols))

    fig, axes = plt.subplots(
        nrows,
        n_cols,
        figsize=figsize,
        squeeze=False,
        sharex=sharex,
        sharey=sharey,
    )
    axes_flat = axes.flatten()

    for i, item in enumerate(items):
        ax = axes_flat[i]
        t = titles[i]
        plot_func(ax=ax, item=item, title=t, **kwargs)

    # Apply outer-axis label hiding after plotting so ticks/labels set by plot_func stay intact
    if sharex or sharey:
        for ax in axes_flat[:n_items]:
            ax.label_outer()

    # # Center y-tick labels after plot_func has drawn them
    # for ax in axes_flat[:n_items]:
    #     for tick in ax.get_yticklabels():
    #         tick.set_ha("center")
    #     ax.tick_params(axis="y", pad=36)

    # Remove any unused subplots if total items don't fill the grid
    for j in range(n_items, len(axes_flat)):
        fig.delaxes(axes_flat[j])

    # Collect handles and labels (including custom legends) from the first subplot that has them
    handles, labels = [], []
    for ax in axes_flat[:n_items]:
        h, l = _extract_legend_items(ax)
        if h:
            handles, labels = h, l
            break

    # Remove legends from individual subplots so only one shared figure legend is shown
    for ax in axes_flat[:n_items]:
        legend = ax.get_legend()
        if legend is not None:
            legend.remove()

    if handles and labels:
        if legend_labels:
            labels = [legend_labels.get(lbl, lbl) for lbl in labels]
        fig.legend(
            handles,
            labels,
            loc='upper center',
            bbox_to_anchor=(0.5, 0.90),
            ncol=min(len(labels), 4),
            frameon=False,
        )

    if title is not None:
        fig.suptitle(title, y=0.88)

    return fig, axes


def save_plot(
    fig: Figure,
    output_path: Path,
    rect: tuple[float, float, float, float] | None = None,
) -> None:
    """Save the figure to the specified path, preserving top spacing for legends and titles."""
    if rect is not None:
        fig.tight_layout(rect=rect)
    elif fig.legends:
        # Reserve top 15% of the figure for suptitle and shared legend
        fig.tight_layout(rect=(0, 0, 1, 0.85))
    else:
        fig.tight_layout()

    fig.savefig(output_path, bbox_inches='tight')
    fig.clear()
    plt.close(fig)
