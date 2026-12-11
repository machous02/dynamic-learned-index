import torch
from torch import Tensor
from torch.nn.modules.loss import _Loss

from dli.loss_functions.shared import DEFAULT_EPS, PADDED_Y_VALUE


class ListNetLoss(_Loss):
    def __init__(
        self,
        *,
        size_average: bool | None = None,
        reduce: bool | None = None,
        reduction: str = 'mean',
    ) -> None:
        super().__init__(size_average, reduce, reduction)

    def forward(self, y_pred: Tensor, y_true: Tensor) -> Tensor:
        return list_net(
            y_pred,
            y_true,
            eps=DEFAULT_EPS,
            padded_value_indicator=PADDED_Y_VALUE,
        )


def list_net(
    y_pred: Tensor, y_true: Tensor, eps: float = DEFAULT_EPS, padded_value_indicator: int = PADDED_Y_VALUE
) -> Tensor:
    """ListNet loss introduced in "Learning to Rank: From Pairwise Approach to Listwise Approach".

    :param y_pred: predictions from the model, shape [batch_size, slate_length]
    :param y_true: ground truth labels, shape [batch_size, slate_length]
    :param eps: epsilon value, used for numerical stability
    :param padded_value_indicator: an indicator of the y_true index containing a padded item, e.g. -1
    :return: loss value, a torch.Tensor
    """
    y_pred = y_pred.clone()
    y_true = y_true.clone()

    mask = y_true == padded_value_indicator
    y_pred[mask] = float('-inf')
    y_true[mask] = float('-inf')

    preds_smax = torch.softmax(y_pred, dim=1)
    true_smax = torch.softmax(y_true, dim=1)

    preds_smax = preds_smax + eps
    preds_log = torch.log(preds_smax)

    return torch.mean(-torch.sum(true_smax * preds_log, dim=1))
