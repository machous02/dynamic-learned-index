from __future__ import annotations

from torch import Tensor
from torch.utils.data import Dataset

"""
    Helper class for labeling data before training.
"""


class FeatureLabeledDataset(Dataset[tuple[dict[str, Tensor], Tensor]]):
    def __init__(self, features: dict[str, Tensor], labels: Tensor) -> None:
        self.features = features
        self.feature_names = list(features.keys())
        self.labels = labels

    def __len__(self) -> int:
        return self.labels.shape[0]

    def __getitem__(self, index: int) -> tuple[dict[str, Tensor], Tensor]:
        return {name: feature[index] for name, feature in self.features.items()}, self.labels[index]
