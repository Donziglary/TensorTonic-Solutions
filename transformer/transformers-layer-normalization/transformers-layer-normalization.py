import torch

def layer_norm(x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Returns x normalized over the last dimension, then scaled by gamma and shifted by beta, with the shape and dtype of x.
    """
    var, mean = torch.var_mean(x, dim=-1, keepdim=True, correction=0)
    
    return gamma * ((x - mean) * torch.rsqrt(var + eps)) + beta
