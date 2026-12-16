import torch

def rmsnorm(x: torch.Tensor, g: torch.Tensor, epsilon: float) -> torch.Tensor:
    
    rms = torch.rsqrt(torch.mean(x.pow(2), dim=-1, keepdim=True) + epsilon)
    return x * rms * g
