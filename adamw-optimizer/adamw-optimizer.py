import numpy as np
from math import sqrt

def adamw_step(w: list, m: list, v: list, grad: list, lr: float = 0.001, beta1: float = 0.9, beta2: float = 0.999, weight_decay: float = 0.01, eps: float = 1e-8) -> dict:
    """
    Returns a dictionary with new_w, new_m, and new_v.
    """
    i = 0
    new_m = []
    new_v = []
    new_w = []

    for momentom, speed, gradian, weight in zip(m, v, grad, w):
        new_m.append((beta1 * momentom) + (1 - beta1) * gradian)
        new_v.append((beta2 * speed) + (1 - beta2) * (gradian ** 2))
        new_w.append(weight - (lr * new_m[i] / (sqrt(new_v[i]) + eps))
                                - (lr * weight_decay * weight)
                              )
        i += 1

            
    return {
        "new_w" : new_w,
        "new_m" : new_m,
        "new_v" : new_v
    }