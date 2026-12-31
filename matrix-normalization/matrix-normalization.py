import numpy as np

def matrix_normalization(matrix: list, axis=None, norm_type: str = "l2") -> np.ndarray:
    """
    Returns a NumPy array with the same shape as matrix.
    """
    matrix = np.asarray(matrix, dtype=np.float32)
    
    if norm_type == "l1":
        x = np.abs(matrix).sum(axis = axis, keepdims=True)

    elif norm_type == "l2":
        x = np.sqrt(np.sum((matrix ** 2),axis = axis, keepdims=True))

    else:
        x = np.max(np.abs(matrix), axis=axis, keepdims=True)
        
    x = np.where(x == 0, 1, x)
    
    return  matrix / x