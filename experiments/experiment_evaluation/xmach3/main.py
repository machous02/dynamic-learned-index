from pathlib import Path

from experiments.experiment_evaluation.xmach3.analysis import (
    Analyzer,
)
from experiments.experiment_evaluation.xmach3.plotter import (
    Plotter,
)
from experiments.experiment_evaluation.xmach3.scenario import (
    DatasetDistribution,
    QueryDistribution,
    Scenario,
)

PARENT_DIR = Path('/home/jan/MUNI/diplomka/DynamicLearnedIndex/experiments/results/eval')
COMPARISONS = [
    'level comparison',
    # 'mdn vs bucket oracle',
    # 'bucket comparison',
    # 'msd comparison',
    # 'mdn vs level oracle',
    # 'mdn vs level vs mdn retrain'
    # 'mdn vs bucket vs mdn retrain'
    # 'mdn vs msd vs mdn retrain'
    # 'bucket early stopping'
    # 'best comparison'
]
DATASETS = [
    '10m',
    # '100m',
    # 'deep1b',
    # 'vibe_imagenet',
    # 'vibe_llama',
]
INTERESTING_BATCHES = [1, 10]
# SCENARIOS = [
#     Scenario(DatasetDistribution.TOTAL_SHIFT, QueryDistribution.OUT_OF_DISTRIBUTION),
# ]
# N_COLS = 1  # Number of columns in the plot grid
# FIGSIZE = (8, 6)  # Size of the figure for each plot

SCENARIOS = [
    # Scenario(DatasetDistribution.UNIFORM, QueryDistribution.IN_DISTRIBUTION),
    # Scenario(DatasetDistribution.UNIFORM, QueryDistribution.OUT_OF_DISTRIBUTION),
    Scenario(DatasetDistribution.TOTAL_SHIFT, QueryDistribution.IN_DISTRIBUTION),
    Scenario(DatasetDistribution.TOTAL_SHIFT, QueryDistribution.OUT_OF_DISTRIBUTION),
]
N_COLS = 2  # Number of columns in the plot grid
FIGSIZE = (12, 6)  # Size of the figure for each plot

SKIP_ANALYSIS: bool = True  # Skip analysis and only generate plots

if __name__ == '__main__':
    for comparison in COMPARISONS:
        comparison_dir = PARENT_DIR / comparison

        analysis_dir = comparison_dir / 'analysis'
        if not SKIP_ANALYSIS:
            analyzer = Analyzer(comparison, comparison_dir, INTERESTING_BATCHES)
            analysis = analyzer.analyze(DATASETS, SCENARIOS)
            analysis.save(analysis_dir)
        else:
            analysis = Analyzer.load_analysis(analysis_dir, datasets=DATASETS, scenarios=SCENARIOS)

        plot_dir = comparison_dir / 'plots'
        plotter = Plotter(N_COLS, FIGSIZE, plot_dir)
        plotter.plot(analysis)
