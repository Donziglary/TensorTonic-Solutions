import numpy as np

def vector_norm_3d(v: list) -> float | np.ndarray:
    v = np.asarray(v)
    return np.sqrt(np.sum(v ** 2, axis=-1))