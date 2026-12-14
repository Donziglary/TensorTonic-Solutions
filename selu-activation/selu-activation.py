from math import exp

def selu(x: list) -> list:
    """
    Returns SELU values. Rounding to four decimal places is optional.
    """
    L = 1.0507
    a = 1.6733
    
    return [L * y if y > 0 else L * a *(exp(y) - 1) for y in x]