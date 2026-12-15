import torch
from torch.nn.functional import relu

def bottleneck_block(x: torch.Tensor, W1: torch.Tensor, W2: torch.Tensor, W3: torch.Tensor, Ws: torch.Tensor | None) -> torch.Tensor:
    """
    Returns the bottleneck residual-block output with shape (batch, out_channels) and the dtype of x.
    """
    if  Ws is not None:
        
        return relu(relu(relu(x @ W1) @ W2) @ W3 + (x @ Ws))
    else:
        return relu(relu(relu(x @ W1) @ W2) @ W3 + x)

