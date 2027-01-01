import torch

def dropout(x: torch.Tensor, p: float, training: bool,
            mask: torch.Tensor) -> torch.Tensor:
    """
    Returns the inverted-dropout output with the shape and dtype of x.
    """
    if not training:
        return x.clone()

    return torch.stack([
        x[i] * mask[i] / (1 - p)
        for i in range(len(x))
    ])

