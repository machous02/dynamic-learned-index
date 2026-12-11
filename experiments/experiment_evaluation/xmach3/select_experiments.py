from collections.abc import Callable
from pathlib import Path

from experiments.experiment_evaluation.xmach3.experiment import (
    Experiment,
)

DIR = Path('/home/jan/MUNI/diplomka/DynamicLearnedIndex/experiments/results/eval/best comparison/data/10m')


def select_experiments(experiments: list[Experiment], condition: Callable[[Experiment], bool]) -> list[Experiment]:
    return [exp for exp in experiments if condition(exp)]


def custom_condition(exp: Experiment) -> bool:
    # return not exp.is_oracle() and exp.has_alpha(set_to=0.01)
    return not exp.is_oracle() and exp.is_mdn() and not exp.is_always_retrained()


experiments = Experiment.many_from_dir(DIR, load_batches=False)

selected_experiments = select_experiments(experiments, custom_condition)

for exp in selected_experiments:
    print(exp.id)
