import numpy as np
from math import sqrt


def cosine_similarity(a: list, b: list) -> float:
    """
    Returns the cosine similarity as a Python float.
    """
    summtion = 0.0
    
    for x, y in zip(a, b):
      summtion += x * y

    linalg = (sqrt(sum(x * x for x in a)) * sqrt(sum(x * x for x in b)))

    if linalg == 0.0:
        return 0
        
    return summtion / linalg