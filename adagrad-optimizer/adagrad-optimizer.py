import numpy as np
from math import sqrt

def adagrad_step(w: list, g: list, G: list, lr: float = 0.01, eps: float = 1e-8) -> dict:
    """
    Returns a dictionary with new_w and new_G.
    """
    lenght = len(w)
    new_w = []
    new_G = []
    
    i = 0
    
    for weight, grad, x in zip(w, g, G):
        new_G.append(x + (grad ** 2))
        new_w.append(w[i] - lr * grad / (sqrt(new_G[i] + eps)))
        i += 1
            
    return {
        "new_w" : np.asarray(new_w),
        "new_G" : np.asarray(new_G)
    }