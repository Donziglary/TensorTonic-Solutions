import torch

def bottleneck_block(x: torch.Tensor, W1: torch.Tensor, W2: torch.Tensor, W3: torch.Tensor, Ws: torch.Tensor | None) -> torch.Tensor:
    shortcut = x if Ws is None else x @ Ws
    out = torch.relu(x @ W1)
    out = torch.relu(out @ W2)
    out = out @ W3
    return torch.relu(out + shortcut)