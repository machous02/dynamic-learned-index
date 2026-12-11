"""Global visualization constants for consistent styling across all visualization functions.

This module consolidates all color, marker, and linestyle specifications used in
experiment visualizations to ensure consistency and simplify maintenance.
"""

# ============================================================================
# IMPLEMENTATION COLORS & MARKERS
# ============================================================================

# Python vs Rust implementation colors and markers
IMPL_COLORS = {
    'python': '#1f77b4',  # blue
    'rust': '#ff7f0e',  # orange
}

IMPL_MARKERS = {
    'python': 'o',  # circle
    'rust': 's',  # square
}

IMPL_LABELS = {
    'python': 'Python',
    'rust': 'Rust',
}

# ============================================================================
# INDEX TYPE COLORS
# ============================================================================

# Colors for different index types in comparative visualizations
INDEX_COLORS = {
    'lmi': '#2ca02c',  # green
    'rust': '#ff7f0e',  # orange
    'ivflat': '#9467bd',  # purple
}

INDEX_LABELS = {
    'lmi': 'LMI',
    'rust': 'Dynamic Learned Index',
    'ivflat': 'IVFFlat',
}

# Optional per-rebuild-strategy colors for Dynamic Learned Index (DLI / 'rust').
# These are used to visually distinguish different rebuild strategies while
# keeping the palette anchored around the DLI base color.
REBUILD_STRATEGY_COLORS = {
    'noRebuild': '#d65f00',  # darker orange
    'basicRebuild': '#ff7f0e',  # base orange (DLI)
    'greedyRebuild': '#ffb480',  # lighter orange
}

# ============================================================================
# DATASET MARKERS & LINESTYLES
# ============================================================================

# Markers to distinguish datasets
DATASET_MARKERS = {
    'deep1b': 'o',  # circle
    'imagenet': 's',  # square
    '10M': '^',  # triangle up
    '100M': 'D',  # diamond
    'llama': 'v',  # triangle down
}

# Linestyles for datasets (to further distinguish when color alone isn't enough)
DATASET_LINESTYLES = {
    'deep1b': '-',  # solid
    'imagenet': '--',  # dashed
    '10M': '-.',  # dash-dot
    '100M': ':',  # dotted
    'llama': '-',  # solid (distinguished by marker)
}

DATASET_NAMES = {
    'deep1b': 'Deep1B',
    'imagenet': 'imagenet-align-640-normalized',
    '10M': 'LAION5B - 10M',
    '100M': 'LAION5B - 100M',
    'llama': 'llama-128-ip',
}

# ============================================================================
# OPERATION TYPE COLORS & STYLES
# ============================================================================

# For insert, delete, search operations
OPERATION_COLORS = {
    'insert': '#2ca02c',  # green
    'delete': '#d62728',  # red
    'search': '#1f77b4',  # blue
}

OPERATION_LINESTYLES = {
    'insert': '-',  # solid
    'delete': '--',  # dashed
    'search': '-',  # solid
}

# ============================================================================
# LINE & MARKER STYLES FOR IDQ vs OOD EXPERIMENTS
# ============================================================================

# In-Distribution Queries (IDQ) styling
IDQ_LINE = {'dash': 'solid', 'width': 2.5}
IDQ_LABEL = 'In-distribution (idq)'
IDQ_MARKER_SYMBOL = 'circle'

# Out-Of-Distribution (OOD) styling
OOD_LINE = {'dash': 'dash', 'width': 2}
OOD_LABEL = 'Cross-distribution'
OOD_MARKER_SYMBOL = 'square'

# ============================================================================
# GENERIC PALETTE FOR MULTIPLE EXPERIMENTS/METHODS
# ============================================================================

# Extended color palette for situations with many different experiments
PALETTE = [
    '#534AB7',  # purple
    '#1D9E75',  # teal
    '#D85A30',  # orange-red
    '#D4537E',  # mauve
    '#378ADD',  # blue
    '#BA7517',  # brown
    '#639922',  # olive
    '#888780',  # gray
    '#5DCAA5',  # cyan
    '#EF9F27',  # gold
]

# ============================================================================
# PLOT STYLING CONSTANTS
# ============================================================================

# Base layout configuration for Plotly figures
PLOTLY_LAYOUT_BASE = {
    'font_family': 'Arial',
    'plot_bgcolor': 'white',
    'paper_bgcolor': 'white',
    'margin': {'t': 80, 'b': 60, 'l': 70, 'r': 40},
    'legend': {
        'bgcolor': 'rgba(255,255,255,0.92)',
        'bordercolor': '#cccccc',
        'borderwidth': 1,
        'tracegroupgap': 12,
    },
}

# Grid styling for plots
GRID_STYLE = {
    'showgrid': True,
    'gridcolor': '#eeeeee',
    'linecolor': '#cccccc',
    'linewidth': 1,
    'zeroline': False,
}

# ============================================================================
# MATPLOTLIB STYLE CONFIGURATION
# ============================================================================

# Matplotlib rcParams for consistent sizing and styling
MPLRC_PARAMS = {
    'lines.linewidth': 1.5,
    'lines.markersize': 6,
    'axes.linewidth': 0.8,
}

# ============================================================================
# SPECIAL COLORS
# ============================================================================

# Diagnostic/reference lines
DIAGONAL_LINE_COLOR = 'k'  # black for diagonal/reference lines
DIAGONAL_LINE_STYLE = '--'  # dashed
DIAGONAL_LINE_WIDTH = 1.5

# Grid and axis lines
GRID_COLOR = '#eeeeee'
AXIS_LINE_COLOR = '#cccccc'
LIGHT_LINE_COLOR = '#bbbbbb'

# Reference lines and annotations
REFERENCE_LINE_DASH = 'dot'
REFERENCE_LINE_COLOR = '#bbbbbb'
REFERENCE_LINE_WIDTH = 1

# ============================================================================
# SCATTER PLOT COLORS
# ============================================================================

# For scatter plots (default color when not specified by group)
SCATTER_COLOR = '#1f77b4'
SCATTER_EDGE_COLOR = 'black'
SCATTER_EDGE_WIDTH = 0.8

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================


def get_color_palette(n_colors: int) -> list[str]:
    """Get n_colors from the palette, cycling if necessary."""
    return [PALETTE[i % len(PALETTE)] for i in range(n_colors)]


def get_impl_style(impl_name: str) -> dict:
    """Get complete style dict for an implementation (color, marker, label)."""
    return {
        'color': IMPL_COLORS.get(impl_name, '#000000'),
        'marker': IMPL_MARKERS.get(impl_name, 'o'),
        'label': IMPL_LABELS.get(impl_name, impl_name),
    }


def get_index_style(index_type: str) -> dict:
    """Get complete style dict for an index type (color, label)."""
    return {
        'color': INDEX_COLORS.get(index_type, '#000000'),
        'label': INDEX_LABELS.get(index_type, index_type),
    }


def get_dataset_style(dataset_name: str) -> dict:
    """Get complete style dict for a dataset (marker, linestyle)."""
    return {
        'marker': DATASET_MARKERS.get(dataset_name, 'o'),
        'linestyle': DATASET_LINESTYLES.get(dataset_name, '-'),
    }


def colors_for(names: list[str]) -> dict[str, str]:
    """Create a color mapping for a list of names using the palette."""
    return {name: PALETTE[i % len(PALETTE)] for i, name in enumerate(sorted(names))}
