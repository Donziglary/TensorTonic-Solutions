import numpy as np

def matrix_trace(A: list) -> float:
    """
    Returns the trace as a float.
    """
    A = np.asarray(A, dtype=np.float32)

    return np.sum([A[i,i]for i in range(A.shape[0])])