import torch

def dropout(x: torch.Tensor, p: float, training: bool,
            mask: torch.Tensor) -> torch.Tensor:
    """
    Returns the inverted-dropout output with the shape and dtype of x.
    """
    
    if not training:
        return x

    if not 0 <= p < 1:
        raise ValueError("p must be in the range [0, 1)")

    return (x * mask) / (1 - p)

