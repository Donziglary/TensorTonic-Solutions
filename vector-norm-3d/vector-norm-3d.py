import numpy as np

def vector_norm_3d(v: list) -> float | np.ndarray:
    result = []

    if isinstance(v[0], list):
        for vector in v:
            s = 0
            for x in vector:
                s += x * x
            result.append(s ** 0.5)

        return np.array(result)

    else:
        s = 0
        for x in v:
            s += x * x

        return s ** 0.5