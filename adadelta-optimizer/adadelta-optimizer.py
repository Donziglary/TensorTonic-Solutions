import numpy as np
from math import sqrt

def adadelta_step(w: list, grad: list, E_grad_sq: list, E_update_sq: list, rho: float = 0.9, eps: float = 1e-6) -> dict:
    """
    Returns a dictionary with new_w, new_E_grad_sq, and new_E_update_sq.
    """
    w = np.asarray(w, dtype = np.float32)
    grad = np.asarray(grad, dtype = np.float32)
    
    E_grad_sq = np.asarray(E_grad_sq, dtype = np.float32)
    E_update_sq = np.asarray(E_update_sq, dtype = np.float32)


    new_E_grad_sq = rho * E_grad_sq + (1 - rho) * (grad ** 2)
    new_w = -1 * np.sqrt(E_update_sq + eps) / np.sqrt(new_E_grad_sq + eps) * grad

    return {
    "new_w" : w + new_w,
    "new_E_grad_sq" : np.asarray(new_E_grad_sq),
    "new_E_update_sq" : rho * E_update_sq + (1 - rho) * (new_w ** 2)
    }
    


        
        