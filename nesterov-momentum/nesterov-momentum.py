import numpy as np

def nesterov_momentum_step(w: list, v: list, grad: list, lr: float = 0.01, momentum: float = 0.9) -> dict:
    """
    Returns a dictionary with new_w and new_v.
    """
    w = np.asarray(w, dtype=np.float32)
    v = np.asarray(v, dtype=np.float32)
    grad = np.asarray(grad, dtype=np.float32)
    
#   w_look = w - (momentum * v)
    new_v = np.multiply(momentum, v)
    new_v += (lr * grad)
    new_w = w - new_v
    
    return {
        "new_w": new_w,
        "new_v": new_v
    }