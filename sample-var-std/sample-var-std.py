from math import sqrt

def sample_var_std(x: list) -> dict:
    """
    Returns a dictionary with variance and standard_deviation.
    """
    lenght = len(x)
    mean = sum(x) / lenght
    variance = (1 / (lenght - 1)) * sum([((y - mean) ** 2) for y in x])
    
    return {
        "variance" : variance,
        "standard_deviation" : sqrt(variance)
    }