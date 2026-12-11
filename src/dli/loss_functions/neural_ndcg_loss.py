from collections.abc import Callable

import numpy as np
import torch
from torch import Tensor
from torch.nn.modules.loss import _Loss

from dli.loss_functions.shared import DEFAULT_EPS, PADDED_Y_VALUE


class NeuralNDCGLoss(_Loss):
    def __init__(  # noqa: PLR0913
        self,
        *,
        padded_value_indicator: float = PADDED_Y_VALUE,
        temperature: float = 1.0,
        powered_relevancies: bool = True,
        k: int | None = None,
        stochastic: bool = False,
        n_samples: int = 32,
        beta: float = 0.1,
        log_scores: bool = True,
        size_average: bool | None = None,
        reduce: bool | None = None,
        reduction: str = 'mean',
    ) -> None:
        super().__init__(size_average, reduce, reduction)
        self.padded_value_indicator = padded_value_indicator
        self.temperature = temperature
        self.powered_relevancies = powered_relevancies
        self.k = k
        self.stochastic = stochastic
        self.n_samples = n_samples
        self.beta = beta
        self.log_scores = log_scores

    def forward(self, y_pred: Tensor, y_true: Tensor) -> Tensor:
        return neural_ndcg(
            y_pred,
            y_true,
            padded_value_indicator=self.padded_value_indicator,
            temperature=self.temperature,
            powered_relevancies=self.powered_relevancies,
            k=self.k,
            stochastic=self.stochastic,
            n_samples=self.n_samples,
            beta=self.beta,
            log_scores=self.log_scores,
        )


def sinkhorn_scaling(mat: Tensor, mask: Tensor | None = None, tol: float = 1e-6, max_iter: int = 50) -> Tensor:
    """Sinkhorn scaling procedure.

    Args:
        mat (Tensor): a tensor of square matrices of shape N x M x M, where N is batch size
        mask (Tensor, optional): a tensor of masks of shape N x M. Defaults to None.
        tol (float, optional): Sinkhorn scaling tolerance. Defaults to 1e-6.
        max_iter (int, optional): maximum number of iterations of the Sinkhorn scaling. Defaults to 50.

    Returns:
        Tensor: a tensor of (approximately) doubly stochastic matrices of shape N x M x M

    """
    if mask is not None:
        mat = mat.masked_fill(mask[:, None, :] | mask[:, :, None], 0.0)
        mat = mat.masked_fill(mask[:, None, :] & mask[:, :, None], 1.0)

    for _ in range(max_iter):
        mat = mat / mat.sum(dim=1, keepdim=True).clamp(min=DEFAULT_EPS)
        mat = mat / mat.sum(dim=2, keepdim=True).clamp(min=DEFAULT_EPS)

        if torch.max(torch.abs(mat.sum(dim=2) - 1.0)) < tol and torch.max(torch.abs(mat.sum(dim=1) - 1.0)) < tol:
            break

    if mask is not None:
        mat = mat.masked_fill(mask[:, None, :] | mask[:, :, None], 0.0)

    return mat


def deterministic_neural_sort(s: Tensor, tau: float, mask: Tensor) -> Tensor:
    """Deterministic neural sort.

    Code taken from "Stochastic Optimization of Sorting Networks via Continuous Relaxations", ICLR 2019.
    Minor modifications applied to the original code (masking).

    Args:
        s (Tensor): values to sort, shape [batch_size, slate_length]
        tau (float): temperature for the final softmax function
        mask (Tensor): mask indicating padded elements

    Returns:
        Tensor: approximate permutation matrices of shape [batch_size, slate_length, slate_length]

    """
    dev = s.device

    n = s.size()[1]
    one = torch.ones((n, 1), dtype=torch.float32, device=dev)
    s = s.masked_fill(mask[:, :, None], -1e8)
    A_s = torch.abs(s - s.permute(0, 2, 1))
    A_s = A_s.masked_fill(mask[:, :, None] | mask[:, None, :], 0.0)

    B = torch.matmul(A_s, torch.matmul(one, torch.transpose(one, 0, 1)))

    temp = [n - m + 1 - 2 * (torch.arange(n - m, device=dev) + 1) for m in mask.squeeze(-1).sum(dim=1)]
    temp = [t.type(torch.float32) for t in temp]
    temp = [torch.cat((t, torch.zeros(n - len(t), device=dev))) for t in temp]
    scaling = torch.stack(temp).type(torch.float32).to(dev)  # type: ignore

    s = s.masked_fill(mask[:, :, None], 0.0)
    C = torch.matmul(s, scaling.unsqueeze(-2))

    P_max = (C - B).permute(0, 2, 1)
    P_max = P_max.masked_fill(mask[:, :, None] | mask[:, None, :], -np.inf)
    P_max = P_max.masked_fill(mask[:, :, None] & mask[:, None, :], 1.0)
    sm = torch.nn.Softmax(-1)
    return sm(P_max / tau)


def sample_gumbel(samples_shape: torch.Size, device: torch.device, eps: float = 1e-10) -> Tensor:
    """Gumbel distribution sampling.

    Code taken from "Stochastic Optimization of Sorting Networks via Continuous Relaxations", ICLR 2019.
    Minor modifications applied to the original code (masking).

    Args:
        samples_shape (torch.Size): shape of the output samples tensor
        device (torch.device): device of the output samples tensor
        eps (float, optional): epsilon for the logarithm function. Defaults to 1e-10.

    Returns:
        Tensor: Gumbel samples tensor of shape samples_shape

    """
    U = torch.rand(samples_shape, device=device)
    return -torch.log(-torch.log(U + eps) + eps)


def stochastic_neural_sort(
    s: Tensor,
    n_samples: int,
    tau: float,
    mask: Tensor,
    *,
    beta: float = 1.0,
    log_scores: bool = True,
    eps: float = 1e-10,
) -> Tensor:
    """Stochastic neural sort.

    Please note that memory complexity grows by factor n_samples.
    Code taken from "Stochastic Optimization of Sorting Networks via Continuous Relaxations", ICLR 2019.
    Minor modifications applied to the original code (masking).

    Args:
        s (Tensor): values to sort, shape [batch_size, slate_length]
        n_samples (int): number of samples (approximations) for each permutation matrix
        tau (float): temperature for the final softmax function
        mask (Tensor): mask indicating padded elements
        beta (float, optional): scale parameter for the Gumbel distribution. Defaults to 1.0.
        log_scores (bool, optional): whether to apply the logarithm function to scores prior to Gumbel perturbation.
        eps (float, optional): epsilon for the logarithm function. Defaults to 1e-10.

    Returns:
        Tensor: approximate permutation matrices of shape [n_samples, batch_size, slate_length, slate_length]

    """
    dev = s.device

    batch_size = s.size()[0]
    n = s.size()[1]
    s_positive = s + torch.abs(s.min())
    samples = beta * sample_gumbel([n_samples, batch_size, n, 1], device=dev)
    if log_scores:
        s_positive = torch.log(s_positive + eps)

    s_perturb = (s_positive + samples).view(n_samples * batch_size, n, 1)
    mask_repeated = mask.repeat_interleave(n_samples, dim=0)

    P_hat = deterministic_neural_sort(s_perturb, tau, mask_repeated)
    return P_hat.view(n_samples, batch_size, n, n)


def __apply_mask_and_get_true_sorted_by_preds(
    y_pred: Tensor, y_true: Tensor, padding_indicator: float = PADDED_Y_VALUE
) -> Tensor:
    mask = y_true == padding_indicator

    y_pred[mask] = float('-inf')
    y_true[mask] = 0.0

    _, indices = y_pred.sort(descending=True, dim=-1)
    return torch.gather(y_true, dim=1, index=indices)


def dcg(
    y_pred: Tensor,
    y_true: Tensor,
    ats: list | None = None,
    gain_function: Callable = lambda x: torch.pow(2, x) - 1,
    padding_indicator: float = PADDED_Y_VALUE,
) -> Tensor:
    """Discounted Cumulative Gain at k.

    Compute DCG at ranks given by ats or at the maximum rank if ats is None.

    Args:
        y_pred (Tensor): predictions from the model, shape [batch_size, slate_length]
        y_true (Tensor): ground truth labels, shape [batch_size, slate_length]
        ats (list, optional): list of ranks for DCG evaluation. If None, maximum rank is used. Defaults to None.
        gain_function (Callable, optional): gain function for the ground truth labels, e.g. torch.pow(2, x) - 1.
        padding_indicator (float, optional): an indicator of the y_true index containing a padded item, e.g. -1.

    Returns:
        Tensor: DCG values for each slate and evaluation position, shape [batch_size, len(ats)]

    """
    y_true = y_true.clone()
    y_pred = y_pred.clone()

    actual_length = y_true.shape[1]

    if ats is None:
        ats = [actual_length]
    ats = [min(at, actual_length) for at in ats]

    true_sorted_by_preds = __apply_mask_and_get_true_sorted_by_preds(y_pred, y_true, padding_indicator)

    discounts = (torch.tensor(1) / torch.log2(torch.arange(true_sorted_by_preds.shape[1], dtype=torch.float) + 2.0)).to(
        device=true_sorted_by_preds.device
    )

    gains = gain_function(true_sorted_by_preds)

    discounted_gains = (gains * discounts)[:, : np.max(ats)]

    cum_dcg = torch.cumsum(discounted_gains, dim=1)

    ats_tensor = torch.tensor(ats, dtype=torch.long) - torch.tensor(1)

    return cum_dcg[:, ats_tensor]


def neural_ndcg(  # noqa: PLR0913
    y_pred: Tensor,
    y_true: Tensor,
    *,
    padded_value_indicator: int = -1,
    temperature: float = 1.0,
    powered_relevancies: bool = True,
    k: int | None = None,
    stochastic: bool = False,
    n_samples: int = 32,
    beta: float = 0.1,
    log_scores: bool = True,
) -> Tensor:
    """NeuralNDCG loss introduced in "NeuralNDCG: Direct Optimisation of a Ranking Metric via Differentiable.

    Relaxation of Sorting" - https://arxiv.org/abs/2102.07831. Based on the NeuralSort algorithm.

    Args:
        y_pred (Tensor): predictions from the model, shape [batch_size, slate_length]
        y_true (Tensor): ground truth labels, shape [batch_size, slate_length]
        padded_value_indicator (int, optional): an indicator of the y_true index containing a padded item, e.g. -1.
        temperature (float, optional): temperature for the NeuralSort algorithm. Defaults to 1.0.
        powered_relevancies (bool, optional): whether to apply 2^x - 1 gain function, x otherwise. Defaults to True.
        k (int | None, optional): rank at which the loss is truncated. Defaults to None.
        stochastic (bool, optional): whether to calculate the stochastic variant. Defaults to False.
        n_samples (int, optional): how many stochastic samples are taken, used if stochastic == True. Defaults to 32.
        beta (float, optional): beta parameter for NeuralSort algorithm, used if stochastic == True. Defaults to 0.1.
        log_scores (bool, optional): log_scores parameter for NeuralSort algorithm, used if stochastic == True.

    Returns:
        Tensor: loss value, a Tensor

    """
    dev = y_pred.device

    if k is None:
        k = y_true.shape[1]

    mask = y_true == padded_value_indicator
    # Choose the deterministic/stochastic variant
    if stochastic:
        P_hat = stochastic_neural_sort(
            y_pred.unsqueeze(-1), n_samples=n_samples, tau=temperature, mask=mask, beta=beta, log_scores=log_scores
        )
    else:
        P_hat = deterministic_neural_sort(y_pred.unsqueeze(-1), tau=temperature, mask=mask).unsqueeze(0)

    # Perform sinkhorn scaling to obtain doubly stochastic permutation matrices
    P_hat = sinkhorn_scaling(
        P_hat.view(P_hat.shape[0] * P_hat.shape[1], P_hat.shape[2], P_hat.shape[3]),
        mask.repeat_interleave(P_hat.shape[0], dim=0),
        tol=1e-6,
        max_iter=50,
    )
    P_hat = P_hat.view(int(P_hat.shape[0] / y_pred.shape[0]), y_pred.shape[0], P_hat.shape[1], P_hat.shape[2])

    # Mask P_hat and apply to true labels, ie approximately sort them
    P_hat = P_hat.masked_fill(mask[None, :, :, None] | mask[None, :, None, :], 0.0)
    y_true_masked = y_true.masked_fill(mask, 0.0).unsqueeze(-1).unsqueeze(0)
    if powered_relevancies:
        y_true_masked = torch.pow(2.0, y_true_masked) - 1.0

    ground_truth = torch.matmul(P_hat, y_true_masked).squeeze(-1)
    discounts = (torch.tensor(1.0) / torch.log2(torch.arange(y_true.shape[-1], dtype=torch.float) + 2.0)).to(dev)
    discounted_gains = ground_truth * discounts

    if powered_relevancies:
        idcg = dcg(y_true, y_true, ats=[k]).permute(1, 0)
    else:
        idcg = dcg(y_true, y_true, ats=[k], gain_function=lambda x: x).permute(1, 0)

    discounted_gains = discounted_gains[:, :, :k]
    ndcg = discounted_gains.sum(dim=-1) / (idcg + DEFAULT_EPS)
    idcg_mask = idcg == 0.0
    ndcg = ndcg.masked_fill(idcg_mask.repeat(ndcg.shape[0], 1), 0.0)

    assert (ndcg < 0.0).sum() >= 0, 'every ndcg should be non-negative'
    if idcg_mask.all():
        return torch.tensor(0.0, device=dev)

    mean_ndcg = ndcg.sum() / ((~idcg_mask).sum() * ndcg.shape[0])  # type: ignore
    return -1.0 * mean_ndcg  # -1 cause we want to maximize NDCG
