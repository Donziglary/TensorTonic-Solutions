import torch
import torch.nn.functional as F


def next_token_loss(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """
    Returns the mean cross-entropy over every position whose target is not -1.
    """

    B, T, V = logits.shape

    logits_flat = logits.reshape(-1, V)
    targets_flat = targets.reshape(-1)

    loss = F.cross_entropy(logits_flat, targets_flat, ignore_index=-1, reduction='mean')
    return float(loss)