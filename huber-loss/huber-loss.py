import numpy as np
from math import fabs

def huber_loss(y_true: list, y_pred: list, delta: float = 1.0) -> float:
    """
    Returns the loss as a float.
    """
    error = 0.0
    loss = 0.0
    
    for yt, yp in zip(y_true, y_pred):
        error = fabs(yt - yp)
        
        if error <= delta:
            loss += 0.5 * error ** 2
        else:
            loss += delta * (error - 0.5 * delta)

    return loss / len(y_true)