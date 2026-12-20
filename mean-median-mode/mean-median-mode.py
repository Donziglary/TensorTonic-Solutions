from collections import Counter
import numpy as np

def mean_median_mode(x: list) -> dict:
    """
    Returns a dictionary with mean, median, and mode.
    """
    x = sorted(x)
    length = len(x)
    
    def median(x:list) -> float:
        if length % 2 == 1:
            return x[length // 2]
        else:
            return (x[length // 2] + x[(length // 2) - 1]) / 2
            
    return {
        "mean" : sum(x) / length,
        "median": median(x),
        "mode": Counter(x).most_common(1)[0][0]
    }
    