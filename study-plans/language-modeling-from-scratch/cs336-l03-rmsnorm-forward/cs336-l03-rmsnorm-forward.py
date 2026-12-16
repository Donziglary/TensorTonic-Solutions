import torch

def rmsnorm(x: torch.Tensor, g: torch.Tensor, epsilon: float) -> torch.Tensor:
    
    rms = torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + epsilon)
    return (x / rms) * g
