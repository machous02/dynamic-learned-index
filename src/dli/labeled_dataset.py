from __future__ import annotations

from torch import Tensor
from torch.utils.data import Dataset

"""
    Helper class for labeling data before training.
"""


class LabeledDataset(Dataset[tuple[Tensor, Tensor]]):
    def __init__(self, X: Tensor, y: Tensor) -> None:
        self.X = X
        self.y = y

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        return self.X[index], self.y[index]
