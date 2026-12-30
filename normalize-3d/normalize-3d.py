import numpy as np

def normalize_3d(v: list) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as v.
    """
    vector = np.asarray(v, dtype=np.float32)
    size = np.sqrt(np.sum(vector ** 2, axis=-1, keepdims=True))
    size = np.where(size==0.0, 1e8, size)

    return vector / size