
import torch
import torch.nn.functional as F

def bottleneck_block(
    x: torch.Tensor,
    W1: torch.Tensor,
    W2: torch.Tensor,
    W3: torch.Tensor,
    Ws: torch.Tensor | None
) -> torch.Tensor:

    shortcut = x if Ws is None else x @ Ws

    out = F.relu(x @ W1)
    out = F.relu(out @ W2)
    out = F.relu(out @ W3 + shortcut)

    return out
