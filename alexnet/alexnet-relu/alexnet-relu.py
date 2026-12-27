import torch

def relu(x: torch.Tensor) -> torch.Tensor:
    """
    Returns the elementwise ReLU of x as a tensor with the shape and dtype of x.
    """
    @torch.compile
    def func(t):
        return torch.where(t > 0, t, 0)
        
    return torch.vmap(func)(x)
    
